"""Task 2.3 RED: InMemoryVectorStore upsert/search/isolation tests."""
import pytest


@pytest.mark.asyncio
async def test_memory_store_upsert_and_search() -> None:
    from ezrag.adapters.stores.memory import InMemoryVectorStore
    from ezrag.core.models import Vector

    store = InMemoryVectorStore()
    vec = Vector(
        id="v1",
        values=[1.0, 0.0, 0.0],
        content="hello",
        metadata={"source": "test"},
        document_id="doc1",
        chunk_index=0,
    )
    await store.upsert([vec])
    results = await store.search([1.0, 0.0, 0.0], top_k=1)
    assert len(results) == 1
    assert results[0].id == "v1"
    assert results[0].content == "hello"


@pytest.mark.asyncio
async def test_memory_store_returns_top_k() -> None:
    from ezrag.adapters.stores.memory import InMemoryVectorStore
    from ezrag.core.models import Vector

    store = InMemoryVectorStore()
    for i in range(5):
        await store.upsert([Vector(
            id=f"v{i}",
            values=[float(i), 0.0, 0.0],
            content=f"chunk {i}",
            metadata={},
            document_id="doc1",
            chunk_index=i,
        )])
    results = await store.search([4.0, 0.0, 0.0], top_k=2)
    assert len(results) == 2


@pytest.mark.asyncio
async def test_memory_store_isolation_new_instance_empty() -> None:
    from ezrag.adapters.stores.memory import InMemoryVectorStore
    from ezrag.core.models import Vector

    store1 = InMemoryVectorStore()
    await store1.upsert([Vector(
        id="v1", values=[1.0, 0.0], content="x", metadata={}, document_id="d1", chunk_index=0,
    )])

    store2 = InMemoryVectorStore()
    results = await store2.search([1.0, 0.0], top_k=5)
    assert results == []


@pytest.mark.asyncio
async def test_memory_store_namespace_filter() -> None:
    from ezrag.adapters.stores.memory import InMemoryVectorStore
    from ezrag.core.models import Vector

    store = InMemoryVectorStore()
    await store.upsert([Vector(
        id="v1", values=[1.0, 0.0], content="ns-a", metadata={}, document_id="d1",
        chunk_index=0, namespace="ns-a",
    )])
    await store.upsert([Vector(
        id="v2", values=[1.0, 0.0], content="ns-b", metadata={}, document_id="d2",
        chunk_index=0, namespace="ns-b",
    )])
    results = await store.search([1.0, 0.0], top_k=5, namespace="ns-a")
    assert len(results) == 1
    assert results[0].id == "v1"


@pytest.mark.asyncio
async def test_memory_store_filter_matching_metadata() -> None:
    from ezrag.adapters.stores.memory import InMemoryVectorStore
    from ezrag.core.models import Vector

    store = InMemoryVectorStore()
    await store.upsert([
        Vector(id="user", values=[1.0, 0.0], content="user", metadata={"role": "user"},
               document_id="d1", chunk_index=0),
        Vector(id="admin", values=[1.0, 0.0], content="admin", metadata={"role": "admin"},
               document_id="d2", chunk_index=0),
    ])
    results = await store.search([1.0, 0.0], top_k=5, filter={"role": "admin"})
    assert len(results) == 1
    assert results[0].id == "admin"


@pytest.mark.asyncio
async def test_memory_store_filter_non_matching_returns_empty() -> None:
    from ezrag.adapters.stores.memory import InMemoryVectorStore
    from ezrag.core.models import Vector

    store = InMemoryVectorStore()
    await store.upsert([
        Vector(id="v1", values=[1.0, 0.0], content="c", metadata={"category": "A"},
               document_id="d1", chunk_index=0),
    ])
    results = await store.search([1.0, 0.0], top_k=5, filter={"category": "B"})
    assert results == []


@pytest.mark.asyncio
async def test_memory_store_filter_none_returns_all() -> None:
    from ezrag.adapters.stores.memory import InMemoryVectorStore
    from ezrag.core.models import Vector

    store = InMemoryVectorStore()
    await store.upsert([
        Vector(id="v1", values=[1.0, 0.0], content="a", metadata={"x": 1},
               document_id="d1", chunk_index=0),
        Vector(id="v2", values=[1.0, 0.0], content="b", metadata={"x": 2},
               document_id="d2", chunk_index=0),
    ])
    results = await store.search([1.0, 0.0], top_k=5, filter=None)
    assert len(results) == 2


@pytest.mark.asyncio
async def test_memory_store_filter_with_namespace() -> None:
    """filter and namespace are orthogonal; both must apply."""
    from ezrag.adapters.stores.memory import InMemoryVectorStore
    from ezrag.core.models import Vector

    store = InMemoryVectorStore()
    await store.upsert([
        Vector(id="a1", values=[1.0, 0.0], content="a1", metadata={"role": "admin"},
               document_id="d1", chunk_index=0, namespace="ns-a"),
        Vector(id="a2", values=[1.0, 0.0], content="a2", metadata={"role": "user"},
               document_id="d2", chunk_index=0, namespace="ns-a"),
        Vector(id="b1", values=[1.0, 0.0], content="b1", metadata={"role": "admin"},
               document_id="d3", chunk_index=0, namespace="ns-b"),
    ])
    results = await store.search([1.0, 0.0], top_k=5, namespace="ns-a", filter={"role": "admin"})
    assert len(results) == 1
    assert results[0].id == "a1"
