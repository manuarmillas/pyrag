"""TDD tests for LLMReranker adapter."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from ezrag.core.models import SearchResult


@pytest.mark.asyncio
async def test_llm_reranker_makes_n_generate_calls() -> None:
    """N results produce exactly N generate() calls."""
    from ezrag.adapters.reranking.llm import LLMReranker

    gen = MagicMock()
    gen.generate = AsyncMock(return_value="0.5")
    reranker = LLMReranker(generator=gen)
    results = [
        SearchResult(id="1", score=0.1, content="doc one", metadata={}),
        SearchResult(id="2", score=0.1, content="doc two", metadata={}),
    ]
    await reranker.rerank("query", results)
    assert gen.generate.call_count == 2


@pytest.mark.asyncio
async def test_llm_reranker_parses_valid_float() -> None:
    """A clean numeric response is parsed as the score."""
    from ezrag.adapters.reranking.llm import LLMReranker

    gen = MagicMock()
    gen.generate = AsyncMock(return_value="0.85")
    reranker = LLMReranker(generator=gen)
    results = [
        SearchResult(id="1", score=0.1, content="doc one", metadata={}),
    ]
    reranked = await reranker.rerank("query", results)
    assert len(reranked) == 1
    assert reranked[0].score == 0.85


@pytest.mark.asyncio
async def test_llm_reranker_parses_prose_containing_float() -> None:
    """A prose response containing a number extracts the first float."""
    from ezrag.adapters.reranking.llm import LLMReranker

    gen = MagicMock()
    gen.generate = AsyncMock(return_value="The relevance score is 0.75 for this document.")
    reranker = LLMReranker(generator=gen)
    results = [
        SearchResult(id="1", score=0.1, content="doc one", metadata={}),
    ]
    reranked = await reranker.rerank("query", results)
    assert len(reranked) == 1
    assert reranked[0].score == 0.75


@pytest.mark.asyncio
async def test_llm_reranker_fallback_on_invalid_string() -> None:
    """A response without any numeric token falls back to 0.0."""
    from ezrag.adapters.reranking.llm import LLMReranker

    gen = MagicMock()
    gen.generate = AsyncMock(return_value="no number here")
    reranker = LLMReranker(generator=gen)
    results = [
        SearchResult(id="1", score=0.1, content="doc one", metadata={}),
    ]
    reranked = await reranker.rerank("query", results)
    assert len(reranked) == 1
    assert reranked[0].score == 0.0


@pytest.mark.asyncio
async def test_llm_reranker_fallback_on_generator_exception() -> None:
    """If the generator raises, the fallback score is used."""
    from ezrag.adapters.reranking.llm import LLMReranker

    gen = MagicMock()
    gen.generate = AsyncMock(side_effect=RuntimeError("boom"))
    reranker = LLMReranker(generator=gen)
    results = [
        SearchResult(id="1", score=0.1, content="doc one", metadata={}),
    ]
    reranked = await reranker.rerank("query", results)
    assert len(reranked) == 1
    assert reranked[0].score == 0.0


@pytest.mark.asyncio
async def test_llm_reranker_sorts_descending() -> None:
    """Results are returned sorted by score descending and originals are preserved."""
    from ezrag.adapters.reranking.llm import LLMReranker

    gen = MagicMock()
    gen.generate = AsyncMock(side_effect=["0.2", "0.9", "0.5"])
    reranker = LLMReranker(generator=gen)
    results = [
        SearchResult(id="1", score=0.1, content="doc one", metadata={}),
        SearchResult(id="2", score=0.1, content="doc two", metadata={}),
        SearchResult(id="3", score=0.1, content="doc three", metadata={}),
    ]
    reranked = await reranker.rerank("query", results)
    scores = [r.score for r in reranked]
    assert scores == sorted(scores, reverse=True)
    assert reranked[0].id == "2"
    assert reranked[1].id == "3"
    assert reranked[2].id == "1"
    for r in results:
        assert r.score == 0.1


@pytest.mark.asyncio
async def test_llm_reranker_clamps_score_above_one() -> None:
    """Scores above 1.0 are clamped to 1.0."""
    from ezrag.adapters.reranking.llm import LLMReranker

    gen = MagicMock()
    gen.generate = AsyncMock(return_value="1.5")
    reranker = LLMReranker(generator=gen)
    results = [
        SearchResult(id="1", score=0.1, content="doc one", metadata={}),
    ]
    reranked = await reranker.rerank("query", results)
    assert reranked[0].score == 1.0


@pytest.mark.asyncio
async def test_llm_reranker_clamps_score_below_zero() -> None:
    """Scores below 0.0 are clamped to 0.0."""
    from ezrag.adapters.reranking.llm import LLMReranker

    gen = MagicMock()
    gen.generate = AsyncMock(return_value="-0.3")
    reranker = LLMReranker(generator=gen)
    results = [
        SearchResult(id="1", score=0.1, content="doc one", metadata={}),
    ]
    reranked = await reranker.rerank("query", results)
    assert reranked[0].score == 0.0
