"""Task 4.1 RED: QueryPipeline integration tests — retrieval, error translation, optional ports."""
import pytest


@pytest.mark.asyncio
async def test_query_returns_results_from_ingested_docs() -> None:
    """Standard query retrieval: ingest then query returns relevant chunks."""
    from ezrag import RAGClient
    from ezrag.core.models import Document

    client = RAGClient()
    await client.ingest([Document(content="Photosynthesis converts light to energy.", id="d1")])

    result = await client.query("photosynthesis", top_k=1)
    assert len(result.results) == 1
    assert isinstance(result.results[0].score, float)
    assert result.query == "photosynthesis"


@pytest.mark.asyncio
async def test_query_top_k_limits_results() -> None:
    """top_k correctly limits the number of returned results."""
    from ezrag import RAGClient
    from ezrag.core.models import Document

    client = RAGClient()
    docs = [Document(content=f"Document number {i}.", id=f"d{i}") for i in range(5)]
    await client.ingest(docs)

    result = await client.query("document", top_k=2)
    assert len(result.results) == 2


@pytest.mark.asyncio
async def test_query_namespace_filters_results() -> None:
    """Query with namespace returns only vectors in that namespace."""
    from ezrag import RAGClient
    from ezrag.core.models import Document

    client = RAGClient()
    await client.ingest([Document(content="In namespace A.", id="a1")], namespace="ns-a")
    await client.ingest([Document(content="In namespace B.", id="b1")], namespace="ns-b")

    result = await client.query("namespace", top_k=5, namespace="ns-a")
    assert len(result.results) == 1
    assert result.results[0].namespace == "ns-a"


@pytest.mark.asyncio
async def test_query_embedding_failure_raises_embedding_error() -> None:
    """EmbeddingError is raised when the embedder fails during query."""
    from ezrag import RAGClient
    from ezrag.core.errors import EmbeddingError
    from ezrag.adapters.stores.memory import InMemoryVectorStore

    class BrokenEmbedder:
        async def embed_documents(self, texts):
            raise RuntimeError("embed broken")

        async def embed_query(self, text):
            raise RuntimeError("embed broken")

    store = InMemoryVectorStore()
    client = RAGClient(embedder=BrokenEmbedder(), store=store)  # type: ignore[arg-type]

    with pytest.raises(EmbeddingError, match="Query embedding failed"):
        await client.query("anything")


@pytest.mark.asyncio
async def test_query_store_failure_raises_vector_store_error() -> None:
    """VectorStoreError is raised when the store fails during search."""
    from ezrag import RAGClient
    from ezrag.core.errors import VectorStoreError
    from ezrag.adapters.embeddings.fake import FakeEmbedder

    class BrokenStore:
        async def upsert(self, vectors):
            pass

        async def search(self, vector, *, top_k=5, namespace=None):
            raise RuntimeError("store broken")

    embedder = FakeEmbedder()
    client = RAGClient(embedder=embedder, store=BrokenStore())  # type: ignore[arg-type]

    with pytest.raises(VectorStoreError, match="Store search failed"):
        await client.query("anything")


@pytest.mark.asyncio
async def test_query_without_generator_has_no_generated_answer() -> None:
    """QueryResult.generated_answer is None when no GeneratorPort is configured."""
    from ezrag import RAGClient
    from ezrag.core.models import Document

    client = RAGClient()
    await client.ingest([Document(content="Some content.", id="d1")])

    result = await client.query("content")
    assert result.generated_answer is None


@pytest.mark.asyncio
async def test_query_with_generator_does_not_generate() -> None:
    """After refactor: QueryResult.generated_answer is always None — query is retrieval-only."""
    from ezrag import RAGClient
    from ezrag.core.models import Document

    class StubGenerator:
        async def generate(self, query: str, context: list[str]) -> str:
            return f"Answer to: {query}"

    client = RAGClient(generator=StubGenerator())  # type: ignore[arg-type]
    await client.ingest([Document(content="About RAG systems.", id="d1")])

    result = await client.query("RAG")
    # Query is retrieval-only — generated_answer is always None
    assert result.generated_answer is None


@pytest.mark.asyncio
async def test_query_and_generate_share_identical_retrieval() -> None:
    """Retrieval parity: query() and generate() return identical sources for the same input.

    This test explicitly proves that both pipelines share the same retrieve_context()
    helper and therefore return the same chunk set (same IDs, same order) when
    issued with identical query/top_k/namespace parameters.
    """
    from ezrag import RAGClient
    from ezrag.core.models import Document

    class StubGenerator:
        async def generate(self, query: str, context: list[str]) -> str:
            return "answer"

    client = RAGClient(generator=StubGenerator())  # type: ignore[arg-type]
    docs = [
        Document(content="Alpha content about RAG.", id="doc-alpha"),
        Document(content="Beta content about retrieval.", id="doc-beta"),
        Document(content="Gamma content about generation.", id="doc-gamma"),
    ]
    await client.ingest(docs)

    query_result = await client.query("RAG retrieval", top_k=2)
    generate_result = await client.generate("RAG retrieval", top_k=2)  # type: ignore[attr-defined]

    # Both pipelines MUST retrieve the exact same chunks (same IDs, same order)
    query_ids = [r.id for r in query_result.results]
    generate_ids = [r.id for r in generate_result.sources]

    assert len(query_ids) == 2, f"query returned {len(query_ids)} results, expected 2"
    assert len(generate_ids) == 2, f"generate returned {len(generate_ids)} results, expected 2"
    assert query_ids == generate_ids, (
        f"Retrieval inconsistency: query={query_ids}, generate={generate_ids}. "
        "Both pipelines must use the same retrieve_context() helper."
    )

    # Triangulation: scores must also match
    query_scores = [r.score for r in query_result.results]
    generate_scores = [r.score for r in generate_result.sources]
    assert query_scores == generate_scores, (
        f"Score inconsistency: query={query_scores}, generate={generate_scores}."
    )


@pytest.mark.asyncio
async def test_query_does_not_call_generator_even_if_provided() -> None:
    """After refactor: query MUST NOT invoke the generator even when one is configured."""
    from ezrag import RAGClient
    from ezrag.core.models import Document

    calls: list[str] = []

    class SpyGenerator:
        async def generate(self, query: str, context: list[str]) -> str:
            calls.append(query)
            return "generated"

    client = RAGClient(generator=SpyGenerator())  # type: ignore[arg-type]
    await client.ingest([Document(content="Some content.", id="d1")])

    result = await client.query("content")
    # The generator MUST NOT have been called
    assert calls == [], f"query() called generator unexpectedly: {calls}"
    # generated_answer must be None since query no longer generates
    assert result.generated_answer is None


# ──────────────────────────────────────────────────────────────────────────────
# Task 3.3 RED: structured query events — RagEvent, correlation, privacy, failure
# ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_query_emits_rag_events_with_shared_correlation_id() -> None:
    """All query events must be RagEvent instances sharing one correlation_id per run."""
    from ezrag import RAGClient
    from ezrag.core.models import Document
    from ezrag.core.ports.events import RagEvent

    events: list[RagEvent] = []

    class RecordingSink:
        async def emit(self, event: RagEvent) -> None:
            events.append(event)

    client = RAGClient(event_sink=RecordingSink())
    await client.ingest([Document(content="Query event test.", id="qe-1")])
    await client.query("event test", top_k=1)

    assert all(isinstance(e, RagEvent) for e in events)
    query_events = [e for e in events if e.pipeline == "query"]
    correlation_ids = {e.correlation_id for e in query_events}
    assert len(correlation_ids) == 1


@pytest.mark.asyncio
async def test_query_event_payload_has_text_length_not_raw_text() -> None:
    """Query event payload must include text_length and NOT include raw text."""
    from ezrag import RAGClient
    from ezrag.core.models import Document
    from ezrag.core.ports.events import RagEvent

    events: list[RagEvent] = []

    class RecordingSink:
        async def emit(self, event: RagEvent) -> None:
            events.append(event)

    client = RAGClient(event_sink=RecordingSink())
    await client.ingest([Document(content="Privacy test doc.", id="priv-q")])
    raw_query = "my private search query"
    await client.query(raw_query, top_k=1)

    started = [e for e in events if e.name == "query.started"]
    assert len(started) == 1
    assert "text_length" in started[0].payload
    assert raw_query not in started[0].payload.values()


@pytest.mark.asyncio
async def test_query_emits_failed_event_on_store_error() -> None:
    """query.failed must be emitted before raising on store error."""
    from ezrag import RAGClient
    from ezrag.core.errors import VectorStoreError
    from ezrag.core.ports.events import RagEvent
    from ezrag.adapters.embeddings.fake import FakeEmbedder

    class BrokenStore:
        async def upsert(self, vectors): pass
        async def search(self, vector, *, top_k=5, namespace=None, filter=None):
            raise RuntimeError("store exploded")

    events: list[RagEvent] = []

    class RecordingSink:
        async def emit(self, event: RagEvent) -> None:
            events.append(event)

    client = RAGClient(
        embedder=FakeEmbedder(),
        store=BrokenStore(),  # type: ignore[arg-type]
        event_sink=RecordingSink(),
    )

    with pytest.raises(VectorStoreError):
        await client.query("failing query")

    failed = [e for e in events if "failed" in e.name]
    assert len(failed) >= 1
