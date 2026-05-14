"""TDD tests for OpenAIEmbedder adapter."""
from __future__ import annotations

import sys
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Phase 1: missing-dependency and constructor tests
# ---------------------------------------------------------------------------


def test_openai_embedder_raises_missing_dependency_when_openai_not_installed() -> None:
    """When openai package is absent, MissingDependencyError is raised on init."""
    from ezrag.core.errors import MissingDependencyError

    with patch.dict(sys.modules, {"openai": None}):
        from importlib import reload

        import ezrag.adapters.embeddings.openai as _mod

        reload(_mod)
        with pytest.raises(MissingDependencyError, match="openai"):
            _mod.OpenAIEmbedder()


def test_openai_embedder_uses_injected_client_without_import() -> None:
    """Constructor with injected client stores the default model string."""
    mock_client = MagicMock()
    from ezrag.adapters.embeddings.openai import OpenAIEmbedder

    embedder = OpenAIEmbedder(client=mock_client)
    assert embedder._model == "text-embedding-3-small"


# ---------------------------------------------------------------------------
# Phase 2: embed_query and embed_documents success paths
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_embed_query_returns_list_of_floats() -> None:
    """embed_query maps the SDK response to list[float]."""
    mock_client = MagicMock()
    embedding_response = MagicMock()
    embedding_response.data = [MagicMock(embedding=[0.1, 0.2, 0.3])]
    mock_client.embeddings.create = AsyncMock(return_value=embedding_response)

    from ezrag.adapters.embeddings.openai import OpenAIEmbedder

    embedder = OpenAIEmbedder(client=mock_client)
    result = await embedder.embed_query("hello")

    assert result == [0.1, 0.2, 0.3]
    mock_client.embeddings.create.assert_called_once()


@pytest.mark.asyncio
async def test_embed_query_passes_correct_model_and_text() -> None:
    """embed_query forwards model and input text to the SDK."""
    mock_client = MagicMock()
    embedding_response = MagicMock()
    embedding_response.data = [MagicMock(embedding=[0.5])]
    mock_client.embeddings.create = AsyncMock(return_value=embedding_response)

    from ezrag.adapters.embeddings.openai import OpenAIEmbedder

    embedder = OpenAIEmbedder(model="text-embedding-3-small", client=mock_client)
    await embedder.embed_query("test input")

    call_kwargs = mock_client.embeddings.create.call_args.kwargs
    assert call_kwargs["model"] == "text-embedding-3-small"
    assert call_kwargs["input"] == "test input"


@pytest.mark.asyncio
async def test_embed_documents_returns_one_vector_per_text() -> None:
    """embed_documents with fewer than batch_size items returns correct count."""
    mock_client = MagicMock()
    embedding_response = MagicMock()
    embedding_response.data = [
        MagicMock(embedding=[0.1]),
        MagicMock(embedding=[0.2]),
    ]
    mock_client.embeddings.create = AsyncMock(return_value=embedding_response)

    from ezrag.adapters.embeddings.openai import OpenAIEmbedder

    embedder = OpenAIEmbedder(client=mock_client)
    result = await embedder.embed_documents(["doc one", "doc two"])

    assert len(result) == 2
    assert result[0] == [0.1]
    assert result[1] == [0.2]


@pytest.mark.asyncio
async def test_embed_documents_splits_5000_into_2048_2048_904() -> None:
    """5000 documents are split into exactly 3 batches: 2048 + 2048 + 904 items."""
    from typing import Any as _Any

    batch_sizes_received: list[int] = []

    async def spy_create(**kwargs: _Any) -> MagicMock:
        batch = kwargs["input"]
        batch_sizes_received.append(len(batch))
        resp = MagicMock()
        resp.data = [MagicMock(embedding=[0.0]) for _ in batch]
        return resp

    mock_client = MagicMock()
    mock_client.embeddings.create = spy_create

    from ezrag.adapters.embeddings.openai import OpenAIEmbedder

    embedder = OpenAIEmbedder(client=mock_client)  # default batch_size=2048
    result = await embedder.embed_documents(["x"] * 5000)

    assert batch_sizes_received == [2048, 2048, 904]
    assert len(result) == 5000
    """embed_documents with N > batch_size makes multiple API calls."""
    batch_size = 3
    texts = ["t1", "t2", "t3", "t4", "t5"]  # 5 texts, batch=3 → 2 calls

    def make_response(items: list[Any]) -> MagicMock:
        resp = MagicMock()
        resp.data = [MagicMock(embedding=[float(i)]) for i in range(len(items))]
        return resp

    call_count = 0

    async def fake_create(**kwargs: Any) -> MagicMock:
        nonlocal call_count
        call_count += 1
        return make_response(kwargs["input"])

    mock_client = MagicMock()
    mock_client.embeddings.create = fake_create

    from ezrag.adapters.embeddings.openai import OpenAIEmbedder

    embedder = OpenAIEmbedder(client=mock_client, batch_size=batch_size)
    result = await embedder.embed_documents(texts)

    assert call_count == 2  # ceil(5/3) = 2
    assert len(result) == 5


@pytest.mark.asyncio
async def test_embed_documents_preserves_order_across_batches() -> None:
    """Results from batched API calls are stitched in original order."""
    batch_size = 2
    texts = ["a", "b", "c"]

    async def fake_create(**kwargs: Any) -> MagicMock:
        batch = kwargs["input"]
        resp = MagicMock()
        # Return embedding = [ord(char)] so we can verify order
        resp.data = [MagicMock(embedding=[float(ord(t))]) for t in batch]
        return resp

    mock_client = MagicMock()
    mock_client.embeddings.create = fake_create

    from ezrag.adapters.embeddings.openai import OpenAIEmbedder

    embedder = OpenAIEmbedder(client=mock_client, batch_size=batch_size)
    result = await embedder.embed_documents(texts)

    assert result == [[float(ord("a"))], [float(ord("b"))], [float(ord("c"))]]


@pytest.mark.asyncio
async def test_embed_documents_passes_dimensions_when_set() -> None:
    """dimensions kwarg is forwarded to SDK only when explicitly set."""
    mock_client = MagicMock()
    embedding_response = MagicMock()
    embedding_response.data = [MagicMock(embedding=[0.1])]
    mock_client.embeddings.create = AsyncMock(return_value=embedding_response)

    from ezrag.adapters.embeddings.openai import OpenAIEmbedder

    embedder = OpenAIEmbedder(client=mock_client, dimensions=512)
    await embedder.embed_documents(["test"])

    call_kwargs = mock_client.embeddings.create.call_args.kwargs
    assert call_kwargs.get("dimensions") == 512


@pytest.mark.asyncio
async def test_embed_documents_omits_dimensions_when_none() -> None:
    """dimensions kwarg is NOT forwarded when it is None."""
    mock_client = MagicMock()
    embedding_response = MagicMock()
    embedding_response.data = [MagicMock(embedding=[0.1])]
    mock_client.embeddings.create = AsyncMock(return_value=embedding_response)

    from ezrag.adapters.embeddings.openai import OpenAIEmbedder

    embedder = OpenAIEmbedder(client=mock_client, dimensions=None)
    await embedder.embed_documents(["test"])

    call_kwargs = mock_client.embeddings.create.call_args.kwargs
    assert "dimensions" not in call_kwargs


@pytest.mark.asyncio
async def test_embed_query_wraps_sdk_exception_in_embedding_error() -> None:
    """SDK exceptions are wrapped in EmbeddingError."""
    mock_client = MagicMock()
    mock_client.embeddings.create = AsyncMock(side_effect=RuntimeError("SDK boom"))

    from ezrag.adapters.embeddings.openai import OpenAIEmbedder
    from ezrag.core.errors import EmbeddingError

    embedder = OpenAIEmbedder(client=mock_client)
    with pytest.raises(EmbeddingError, match="SDK boom"):
        await embedder.embed_query("bad input")


@pytest.mark.asyncio
async def test_embed_documents_wraps_sdk_exception_in_embedding_error() -> None:
    """SDK exceptions in embed_documents are wrapped in EmbeddingError."""
    mock_client = MagicMock()
    mock_client.embeddings.create = AsyncMock(side_effect=RuntimeError("API fail"))

    from ezrag.adapters.embeddings.openai import OpenAIEmbedder
    from ezrag.core.errors import EmbeddingError

    embedder = OpenAIEmbedder(client=mock_client)
    with pytest.raises(EmbeddingError, match="API fail"):
        await embedder.embed_documents(["doc"])
