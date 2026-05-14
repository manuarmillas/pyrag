"""TDD tests for LocalReranker adapter."""
from __future__ import annotations

import pytest

from ezrag.core.models import SearchResult


@pytest.mark.asyncio
async def test_local_reranker_scores_and_sorts_descending() -> None:
    """Keyword overlap produces scores in [0,1] and results are sorted descending."""
    from ezrag.adapters.reranking.local import LocalReranker

    reranker = LocalReranker()
    query = "machine learning"
    results = [
        SearchResult(id="1", score=0.5, content="Machine learning is a subset of AI", metadata={}),
        SearchResult(id="2", score=0.5, content="Cats are cute animals", metadata={}),
        SearchResult(id="3", score=0.5, content="Learning machines are used in manufacturing", metadata={}),
    ]
    reranked = await reranker.rerank(query, results)
    assert len(reranked) == 3
    for r in reranked:
        assert 0.0 <= r.score <= 1.0
    scores = [r.score for r in reranked]
    assert scores == sorted(scores, reverse=True)
    # Most relevant should be id "1" because of strong overlap
    assert reranked[0].id == "1"
    # Original results must remain unchanged
    for r in results:
        assert r.score == 0.5


@pytest.mark.asyncio
async def test_local_reranker_empty_query_returns_zero_scores() -> None:
    """Empty query yields a score of 0.0 for every result."""
    from ezrag.adapters.reranking.local import LocalReranker

    reranker = LocalReranker()
    query = ""
    results = [
        SearchResult(id="1", score=0.5, content="Some content", metadata={}),
    ]
    reranked = await reranker.rerank(query, results)
    assert len(reranked) == 1
    assert reranked[0].score == 0.0
    assert results[0].score == 0.5


@pytest.mark.asyncio
async def test_local_reranker_empty_doc_returns_zero_score() -> None:
    """Empty document content yields a score of 0.0."""
    from ezrag.adapters.reranking.local import LocalReranker

    reranker = LocalReranker()
    query = "test query"
    results = [
        SearchResult(id="1", score=0.5, content="", metadata={}),
    ]
    reranked = await reranker.rerank(query, results)
    assert len(reranked) == 1
    assert reranked[0].score == 0.0
    assert results[0].score == 0.5


@pytest.mark.asyncio
async def test_local_reranker_identical_query_and_doc_scores_one() -> None:
    """Identical query and document terms yield a perfect score of 1.0."""
    from ezrag.adapters.reranking.local import LocalReranker

    reranker = LocalReranker()
    query = "exact match"
    results = [
        SearchResult(id="1", score=0.5, content="exact match", metadata={}),
    ]
    reranked = await reranker.rerank(query, results)
    assert len(reranked) == 1
    assert reranked[0].score == 1.0
