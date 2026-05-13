"""TDD tests for retrieve_context pipeline helper."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from pyrag.core.models import SearchResult
from pyrag.core.pipeline.retrieval import retrieve_context


@pytest.mark.asyncio
async def test_retrieve_context_with_no_reranker_returns_original_results() -> None:
    """When reranker is None, the original store results are returned unaltered."""
    embedder = MagicMock()
    embedder.embed_query = AsyncMock(return_value=[0.1, 0.2, 0.3])

    original_results = [
        SearchResult(id="a", score=0.5, content="doc a", metadata={}),
        SearchResult(id="b", score=0.3, content="doc b", metadata={}),
    ]
    store = MagicMock()
    store.search = AsyncMock(return_value=original_results)

    results = await retrieve_context(
        embedder=embedder,  # type: ignore[arg-type]
        store=store,  # type: ignore[arg-type]
        reranker=None,
        text="query",
        top_k=2,
    )

    assert results == original_results
    assert all(r.score == orig.score for r, orig in zip(results, original_results))
    embedder.embed_query.assert_awaited_once_with("query")
    store.search.assert_awaited_once_with([0.1, 0.2, 0.3], top_k=2, namespace=None)


@pytest.mark.asyncio
async def test_retrieve_context_with_reranker_calls_reranker_and_returns_reranked_results() -> None:
    """When a reranker is provided, it is called and its output is returned."""
    embedder = MagicMock()
    embedder.embed_query = AsyncMock(return_value=[0.1, 0.2, 0.3])

    original_results = [
        SearchResult(id="a", score=0.5, content="doc a", metadata={}),
        SearchResult(id="b", score=0.3, content="doc b", metadata={}),
    ]
    store = MagicMock()
    store.search = AsyncMock(return_value=original_results)

    reranked_results = [
        SearchResult(id="b", score=0.9, content="doc b", metadata={}),
        SearchResult(id="a", score=0.1, content="doc a", metadata={}),
    ]
    mock_reranker = MagicMock()
    mock_reranker.rerank = AsyncMock(return_value=reranked_results)

    results = await retrieve_context(
        embedder=embedder,  # type: ignore[arg-type]
        store=store,  # type: ignore[arg-type]
        reranker=mock_reranker,  # type: ignore[arg-type]
        text="query",
        top_k=2,
    )

    assert results == reranked_results
    mock_reranker.rerank.assert_awaited_once_with("query", original_results)
    embedder.embed_query.assert_awaited_once_with("query")
    store.search.assert_awaited_once_with([0.1, 0.2, 0.3], top_k=2, namespace=None)
