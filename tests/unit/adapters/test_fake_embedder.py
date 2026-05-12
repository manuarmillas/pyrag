"""Task 2.3 RED: FakeEmbedder determinism tests."""
import pytest


@pytest.mark.asyncio
async def test_fake_embedder_returns_list_of_floats() -> None:
    from pyrag.adapters.embeddings.fake import FakeEmbedder

    embedder = FakeEmbedder()
    result = await embedder.embed_query("hello world")
    assert isinstance(result, list)
    assert len(result) > 0
    assert all(isinstance(v, float) for v in result)


@pytest.mark.asyncio
async def test_fake_embedder_deterministic_same_text() -> None:
    from pyrag.adapters.embeddings.fake import FakeEmbedder

    embedder = FakeEmbedder()
    v1 = await embedder.embed_query("same text")
    v2 = await embedder.embed_query("same text")
    assert v1 == v2


@pytest.mark.asyncio
async def test_fake_embedder_different_texts_differ() -> None:
    from pyrag.adapters.embeddings.fake import FakeEmbedder

    embedder = FakeEmbedder()
    v1 = await embedder.embed_query("apple")
    v2 = await embedder.embed_query("banana")
    assert v1 != v2


@pytest.mark.asyncio
async def test_fake_embedder_embed_documents_batch() -> None:
    from pyrag.adapters.embeddings.fake import FakeEmbedder

    embedder = FakeEmbedder()
    texts = ["doc one", "doc two", "doc three"]
    results = await embedder.embed_documents(texts)
    assert len(results) == 3
    # each item is a list of floats
    assert all(isinstance(v, list) for v in results)
