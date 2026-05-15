"""Task 3.1 RED: RAGClient.ingest() integration tests."""
from __future__ import annotations

from typing import Sequence

import pytest


@pytest.mark.asyncio
async def test_ingest_stores_documents_in_memory_store() -> None:
    from ezrag import RAGClient
    from ezrag.core.models import Document

    client = RAGClient()
    docs = [Document(content="The sky is blue.", id="d1")]
    await client.ingest(docs)

    # verify via query that the chunk was stored
    result = await client.query("sky", top_k=1)
    assert len(result.results) == 1
    assert "sky" in result.results[0].content.lower() or result.results[0].document_id == "d1"


@pytest.mark.asyncio
async def test_ingest_namespace_propagates_to_store() -> None:
    from ezrag import RAGClient
    from ezrag.core.models import Document

    client = RAGClient()
    docs = [Document(content="Namespace test doc.", id="d2")]
    await client.ingest(docs, namespace="ns-test")

    result = await client.query("test", top_k=5, namespace="ns-test")
    assert len(result.results) >= 1
    assert all(r.namespace == "ns-test" for r in result.results)


@pytest.mark.asyncio
async def test_ingest_emits_lifecycle_events() -> None:
    from ezrag import RAGClient
    from ezrag.core.models import Document
    from ezrag.core.ports.events import RagEvent

    events: list[RagEvent] = []

    class RecordingSink:
        async def emit(self, event: RagEvent) -> None:
            events.append(event)

    client = RAGClient(event_sink=RecordingSink())
    docs = [Document(content="Event tracking doc.", id="d3")]
    await client.ingest(docs)

    event_names = [e.name for e in events]
    assert "ingest.started" in event_names
    assert "ingest.completed" in event_names


@pytest.mark.asyncio
async def test_ingest_empty_document_raises_validation_error() -> None:
    from ezrag import RAGClient, ValidationError
    from ezrag.core.models import Document

    client = RAGClient()
    with pytest.raises(ValidationError):
        await client.ingest([Document(content="")])


@pytest.mark.asyncio
async def test_ingest_raises_vector_store_error_wraps_any_adapter_exception() -> None:
    """Triangulation: any exception from the store adapter is wrapped as VectorStoreError."""
    from ezrag import VectorStoreError
    from ezrag.core.models import Document, Vector, VectorValues
    from ezrag.core.pipeline.ingest import IngestPipeline
    from ezrag.core.ports.embeddings import EmbeddingPort
    from ezrag.core.ports.vector_store import VectorStorePort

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
    AND raise a standard ezrag domain exception (VectorStoreError)
    """
    from ezrag import VectorStoreError
    from ezrag.core.models import Document, Vector, VectorValues
    from ezrag.core.pipeline.ingest import IngestPipeline
    from ezrag.core.ports.embeddings import EmbeddingPort
    from ezrag.core.ports.vector_store import VectorStorePort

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


# ---------------------------------------------------------------------------
# Task 1.3 — Beta Quality Gates: strict EmbeddingError message match
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ingest_raises_embedding_error_with_specific_message() -> None:
    """Spec: Strict Ingest Error Matching — EmbeddingError message must match exactly.

    GIVEN the ingest pipeline encounters an embedding failure
    WHEN the integration test asserts the error
    THEN the test MUST match the specific EmbeddingError string (not just the exception type).
    """
    from ezrag import EmbeddingError
    from ezrag.core.models import Document, VectorValues
    from ezrag.core.pipeline.ingest import IngestPipeline
    from ezrag.core.ports.embeddings import EmbeddingPort
    from ezrag.core.ports.vector_store import VectorStorePort
    from ezrag.core.models import Vector

    class FailingEmbedder(EmbeddingPort):
        async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
            raise ConnectionError("upstream timeout")

        async def embed_query(self, text: str) -> list[float]:
            return [0.0]

    class StubStore(VectorStorePort):
        async def upsert(self, vectors: Sequence[Vector]) -> None:
            pass

        async def search(
            self,
            vector: VectorValues,
            *,
            top_k: int = 5,
            namespace: str | None = None,
            filter=None,
        ) -> list:
            return []

    pipeline = IngestPipeline(embedder=FailingEmbedder(), store=StubStore())
    docs = [Document(content="A doc that triggers an embedding error.", id="emb-fail")]

    with pytest.raises(EmbeddingError, match="Embedding failed"):
        await pipeline.run(docs)


@pytest.mark.asyncio
async def test_ingest_raises_vector_store_error_with_specific_message() -> None:
    """Triangulation: VectorStoreError message match using pytest.raises(match=...).

    Ensures store failures expose the 'Store upsert failed' message to users.
    """
    from ezrag import VectorStoreError
    from ezrag.core.models import Document, Vector, VectorValues
    from ezrag.core.pipeline.ingest import IngestPipeline
    from ezrag.core.ports.embeddings import EmbeddingPort
    from ezrag.core.ports.vector_store import VectorStorePort

    class FastEmbedder(EmbeddingPort):
        async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
            return [[0.1] for _ in texts]

        async def embed_query(self, text: str) -> list[float]:
            return [0.1]

    class FailingStore(VectorStorePort):
        async def upsert(self, vectors: Sequence[Vector]) -> None:
            raise OSError("disk full")

        async def search(
            self,
            vector: VectorValues,
            *,
            top_k: int = 5,
            namespace: str | None = None,
            filter=None,
        ) -> list:
            return []

    pipeline = IngestPipeline(embedder=FastEmbedder(), store=FailingStore())
    docs = [Document(content="Store will fail on upsert.", id="store-fail")]

    with pytest.raises(VectorStoreError, match="Store upsert failed"):
        await pipeline.run(docs)


@pytest.mark.asyncio
async def test_ingest_multiple_documents() -> None:
    from ezrag import RAGClient
    from ezrag.core.models import Document

    client = RAGClient()
    docs = [
        Document(content="First document about cats.", id="doc-a"),
        Document(content="Second document about dogs.", id="doc-b"),
    ]
    await client.ingest(docs)

    result = await client.query("cats", top_k=5)
    assert len(result.results) >= 1


# ──────────────────────────────────────────────
# Phase 5: Chunker integration scenarios (RED)
# ──────────────────────────────────────────────


@pytest.mark.asyncio
async def test_ingest_default_produces_single_vector() -> None:
    """Spec: Pipeline with default chunker → exactly one vector per document."""
    from ezrag.adapters.stores.memory import InMemoryVectorStore
    from ezrag.core.models import Document
    from ezrag.core.pipeline.ingest import IngestPipeline

    class FakeEmbedder:
        async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
            return [[0.1] * 3 for _ in texts]

        async def embed_query(self, text: str) -> list[float]:
            return [0.1] * 3

    store = InMemoryVectorStore()
    pipeline = IngestPipeline(embedder=FakeEmbedder(), store=store)  # type: ignore[arg-type]
    doc = Document(content="Hello ingest pipeline.", id="d-single")
    await pipeline.run([doc])

    results = await store.search([0.1] * 3, top_k=10)
    assert len(results) == 1
    assert results[0].document_id == "d-single"


@pytest.mark.asyncio
async def test_ingest_with_recursive_chunker_stores_multiple_vectors() -> None:
    """Spec: Pipeline with custom chunker → one vector per chunk, same document_id."""
    from ezrag.adapters.chunking.recursive import RecursiveChunker
    from ezrag.adapters.stores.memory import InMemoryVectorStore
    from ezrag.core.models import Document
    from ezrag.core.pipeline.ingest import IngestPipeline

    class FakeEmbedder:
        async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
            return [[0.1] * 3 for _ in texts]

        async def embed_query(self, text: str) -> list[float]:
            return [0.1] * 3

    # 3 paragraphs, each forced into its own chunk
    content = "Para one content.\n\nPara two content.\n\nPara three content."
    store = InMemoryVectorStore()
    chunker = RecursiveChunker(max_chunk_size=20, chunk_overlap=0)
    pipeline = IngestPipeline(embedder=FakeEmbedder(), store=store, chunker=chunker)  # type: ignore[arg-type,call-arg]
    doc = Document(content=content, id="doc-multi")
    await pipeline.run([doc])

    results = await store.search([0.1] * 3, top_k=20)
    assert len(results) > 1
    assert all(r.document_id == "doc-multi" for r in results)


@pytest.mark.asyncio
async def test_ingest_assigns_document_id_before_chunking_when_missing() -> None:
    """Spec: Document ID pre-generation — all chunks share same document_id."""
    from ezrag.adapters.chunking.recursive import RecursiveChunker
    from ezrag.adapters.stores.memory import InMemoryVectorStore
    from ezrag.core.models import Document
    from ezrag.core.pipeline.ingest import IngestPipeline

    class FakeEmbedder:
        async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
            return [[0.2] * 3 for _ in texts]

        async def embed_query(self, text: str) -> list[float]:
            return [0.2] * 3

    content = "Word " * 30  # long enough to split
    store = InMemoryVectorStore()
    chunker = RecursiveChunker(max_chunk_size=20, chunk_overlap=0)
    pipeline = IngestPipeline(embedder=FakeEmbedder(), store=store, chunker=chunker)  # type: ignore[arg-type,call-arg]
    doc = Document(content=content)  # no id!
    await pipeline.run([doc])

    results = await store.search([0.2] * 3, top_k=20)
    assert len(results) > 0
    # All vectors must share the same auto-generated document_id
    doc_ids = {r.document_id for r in results}
    assert len(doc_ids) == 1


@pytest.mark.asyncio
async def test_ragclient_accepts_chunker_parameter() -> None:
    """Spec: facade wiring — RAGClient(chunker=...) passes chunker into ingest."""
    from ezrag import RAGClient
    from ezrag.adapters.chunking.recursive import RecursiveChunker
    from ezrag.core.models import Document

    chunker = RecursiveChunker(max_chunk_size=20, chunk_overlap=0)
    client = RAGClient(chunker=chunker)  # type: ignore[call-arg]
    content = "Word " * 30
    await client.ingest([Document(content=content, id="facade-doc")])

    result = await client.query("word", top_k=20)
    assert len(result.results) > 1
    assert all(r.document_id == "facade-doc" for r in result.results)


# ──────────────────────────────────────────────────────────────────────────────
# Task 3.1 RED: structured ingest events — correlation, privacy, failure
# ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_ingest_events_share_one_correlation_id_per_run() -> None:
    """All events in a single ingest run must share one correlation_id."""
    from ezrag import RAGClient
    from ezrag.core.models import Document
    from ezrag.core.ports.events import RagEvent

    events: list[RagEvent] = []

    class RecordingSink:
        async def emit(self, event: RagEvent) -> None:
            events.append(event)

    client = RAGClient(event_sink=RecordingSink())
    await client.ingest([Document(content="Correlation test.", id="corr-1")])

    correlation_ids = {e.correlation_id for e in events}
    assert len(correlation_ids) == 1, f"Expected 1 correlation_id, got: {correlation_ids}"


@pytest.mark.asyncio
async def test_ingest_event_payloads_include_counts() -> None:
    """Ingest events must include text_length or counts in payload."""
    from ezrag import RAGClient
    from ezrag.core.models import Document
    from ezrag.core.ports.events import RagEvent

    events: list[RagEvent] = []

    class RecordingSink:
        async def emit(self, event: RagEvent) -> None:
            events.append(event)

    client = RAGClient(event_sink=RecordingSink())
    await client.ingest([Document(content="Payload test doc.", id="pay-1")])

    started_events = [e for e in events if e.name == "ingest.started"]
    assert len(started_events) == 1
    assert "count" in started_events[0].payload


@pytest.mark.asyncio
async def test_ingest_emits_failed_event_before_raising() -> None:
    """On ingest failure, ingest.failed is emitted before the exception propagates."""
    from ezrag.core.models import Document, Vector, VectorValues
    from ezrag.core.pipeline.ingest import IngestPipeline
    from ezrag.core.ports.embeddings import EmbeddingPort
    from ezrag.core.ports.events import RagEvent
    from ezrag.core.ports.vector_store import VectorStorePort

    class FakeEmbedder(EmbeddingPort):
        async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
            return [[0.1] for _ in texts]

        async def embed_query(self, text: str) -> list[float]:
            return [0.1]

    class FailingStore(VectorStorePort):
        async def upsert(self, vectors: Sequence[Vector]) -> None:
            raise RuntimeError("disk full")

        async def search(self, vector: VectorValues, *, top_k: int = 5, namespace: str | None = None, filter=None) -> list:
            return []

    events: list[RagEvent] = []

    class RecordingSink:
        async def emit(self, event: RagEvent) -> None:
            events.append(event)

    pipeline = IngestPipeline(embedder=FakeEmbedder(), store=FailingStore(), event_sink=RecordingSink())
    with pytest.raises(Exception):
        await pipeline.run([Document(content="Fail doc.", id="fail-ev")])

    failed_events = [e for e in events if e.name == "ingest.failed"]
    assert len(failed_events) == 1
    assert failed_events[0].error is not None
