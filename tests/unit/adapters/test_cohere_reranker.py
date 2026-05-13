"""TDD tests for CohereReranker adapter."""
from __future__ import annotations

import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pyrag.core.errors import MissingDependencyError
from pyrag.core.models import SearchResult


def test_cohere_reranker_raises_missing_dependency_when_cohere_not_installed() -> None:
    """When cohere package is absent and no client is injected, MissingDependencyError is raised on init."""
    with patch.dict(sys.modules, {"cohere": None}):
        from importlib import reload

        import pyrag.adapters.reranking.cohere as _mod

        reload(_mod)
        with pytest.raises(MissingDependencyError, match="cohere"):
            _mod.CohereReranker()


def test_cohere_reranker_uses_injected_client_without_import() -> None:
    """Constructor with injected client stores the default model string."""
    mock_client = MagicMock()
    from pyrag.adapters.reranking.cohere import CohereReranker

    reranker = CohereReranker(client=mock_client)
    assert reranker._model == "rerank-v3.5"


@pytest.mark.asyncio
async def test_cohere_reranker_maps_index_and_relevance_score() -> None:
    """rerank maps Cohere v2 response indices to scores and returns sorted copies."""
    from pyrag.adapters.reranking.cohere import CohereReranker

    mock_client = MagicMock()
    mock_result_0 = MagicMock(index=0, relevance_score=0.9)
    mock_result_1 = MagicMock(index=1, relevance_score=0.3)
    mock_response = MagicMock(results=[mock_result_0, mock_result_1])
    mock_client.v2.rerank = AsyncMock(return_value=mock_response)

    reranker = CohereReranker(client=mock_client)
    results = [
        SearchResult(id="a", score=0.5, content="doc a", metadata={}),
        SearchResult(id="b", score=0.5, content="doc b", metadata={}),
    ]
    reranked = await reranker.rerank("query", results)

    assert len(reranked) == 2
    # Sorted descending: a (0.9) then b (0.3)
    assert reranked[0].id == "a"
    assert reranked[0].score == 0.9
    assert reranked[1].id == "b"
    assert reranked[1].score == 0.3
    # Originals unchanged
    assert results[0].score == 0.5
    assert results[1].score == 0.5

    mock_client.v2.rerank.assert_awaited_once()
    call_kwargs = mock_client.v2.rerank.call_args.kwargs
    assert call_kwargs["model"] == "rerank-v3.5"
    assert call_kwargs["query"] == "query"
    assert call_kwargs["top_n"] == 2
    assert len(call_kwargs["documents"]) == 2
