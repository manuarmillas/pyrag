"""Task 4.1 RED: QueryPipeline integration tests — retrieval, error translation, optional ports."""
import pytest


@pytest.mark.asyncio
async def test_query_returns_results_from_ingested_docs() -> None:
    """Standard query retrieval: ingest then query returns relevant chunks."""
    from pyrag import RAGClient
    from pyrag.core.models import Document

    client = RAGClient()
    await client.ingest([Document(content="Photosynthesis converts light to energy.", id="d1")])

    result = await client.query("photosynthesis", top_k=1)
    assert len(result.results) == 1
    assert isinstance(result.results[0].score, float)
    assert result.query == "photosynthesis"


@pytest.mark.asyncio
async def test_query_top_k_limits_results() -> None:
    """top_k correctly limits the number of returned results."""
    from pyrag import RAGClient
    from pyrag.core.models import Document

    client = RAGClient()
    docs = [Document(content=f"Document number {i}.", id=f"d{i}") for i in range(5)]
    await client.ingest(docs)

    result = await client.query("document", top_k=2)
    assert len(result.results) == 2


@pytest.mark.asyncio
async def test_query_namespace_filters_results() -> None:
    """Query with namespace returns only vectors in that namespace."""
    from pyrag import RAGClient
    from pyrag.core.models import Document

    client = RAGClient()
    await client.ingest([Document(content="In namespace A.", id="a1")], namespace="ns-a")
    await client.ingest([Document(content="In namespace B.", id="b1")], namespace="ns-b")

    result = await client.query("namespace", top_k=5, namespace="ns-a")
    assert len(result.results) == 1
    assert result.results[0].namespace == "ns-a"


@pytest.mark.asyncio
async def test_query_embedding_failure_raises_embedding_error() -> None:
    """EmbeddingError is raised when the embedder fails during query."""
    from pyrag import RAGClient
    from pyrag.core.errors import EmbeddingError
    from pyrag.adapters.stores.memory import InMemoryVectorStore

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
    from pyrag import RAGClient
    from pyrag.core.errors import VectorStoreError
    from pyrag.adapters.embeddings.fake import FakeEmbedder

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
    from pyrag import RAGClient
    from pyrag.core.models import Document

    client = RAGClient()
    await client.ingest([Document(content="Some content.", id="d1")])

    result = await client.query("content")
    assert result.generated_answer is None


@pytest.mark.asyncio
async def test_query_with_generator_includes_generated_answer() -> None:
    """QueryResult.generated_answer is populated when GeneratorPort is configured."""
    from pyrag import RAGClient
    from pyrag.core.models import Document

    class StubGenerator:
        async def generate(self, query: str, context: list[str]) -> str:
            return f"Answer to: {query}"

    client = RAGClient(generator=StubGenerator())  # type: ignore[arg-type]
    await client.ingest([Document(content="About RAG systems.", id="d1")])

    result = await client.query("RAG")
    assert result.generated_answer == "Answer to: RAG"
