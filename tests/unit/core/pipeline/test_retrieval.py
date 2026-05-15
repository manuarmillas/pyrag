"""TDD tests for retrieve_context pipeline helper."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from ezrag.core.models import SearchResult
from ezrag.core.pipeline.retrieval import retrieve_context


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


# ──────────────────────────────────────────────────────────────────────────────
# Task 2.1 RED: retrieval event emission with EventContext/EventSink
# ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_retrieve_context_emits_retrieval_events_when_sink_provided() -> None:
    """When event_sink and event_context provided, retrieval emits lifecycle events."""
    from ezrag.core.ports.events import EventContext, RagEvent

    embedder = MagicMock()
    embedder.embed_query = AsyncMock(return_value=[0.1])

    results = [SearchResult(id="a", score=0.5, content="doc a", metadata={})]
    store = MagicMock()
    store.search = AsyncMock(return_value=results)

    emitted: list[RagEvent] = []

    class RecordingSink:
        async def emit(self, event: RagEvent) -> None:
            emitted.append(event)

    ctx = EventContext(correlation_id="cid-test", pipeline="retrieval")
    sink = RecordingSink()

    await retrieve_context(
        embedder=embedder,  # type: ignore[arg-type]
        store=store,  # type: ignore[arg-type]
        reranker=None,
        text="query",
        top_k=1,
        event_sink=sink,  # type: ignore[arg-type]
        event_context=ctx,
    )

    event_names = [e.name for e in emitted]
    assert "retrieval.embedded" in event_names
    assert "retrieval.store_queried" in event_names
    assert "retrieval.completed" in event_names


@pytest.mark.asyncio
async def test_retrieve_context_events_share_correlation_id() -> None:
    """All retrieval events must share the same correlation_id from EventContext."""
    from ezrag.core.ports.events import EventContext, RagEvent

    embedder = MagicMock()
    embedder.embed_query = AsyncMock(return_value=[0.1])
    store = MagicMock()
    store.search = AsyncMock(return_value=[])

    emitted: list[RagEvent] = []

    class RecordingSink:
        async def emit(self, event: RagEvent) -> None:
            emitted.append(event)

    ctx = EventContext(correlation_id="shared-cid", pipeline="retrieval")
    await retrieve_context(
        embedder=embedder,  # type: ignore[arg-type]
        store=store,  # type: ignore[arg-type]
        reranker=None,
        text="test",
        top_k=1,
        event_sink=RecordingSink(),  # type: ignore[arg-type]
        event_context=ctx,
    )

    assert all(e.correlation_id == "shared-cid" for e in emitted)
    assert len(emitted) >= 2


@pytest.mark.asyncio
async def test_retrieve_context_emits_failure_event_on_store_error() -> None:
    """On store search failure, retrieval.failed is emitted before re-raising."""
    from ezrag.core.errors import VectorStoreError
    from ezrag.core.ports.events import EventContext, RagEvent

    embedder = MagicMock()
    embedder.embed_query = AsyncMock(return_value=[0.1])
    store = MagicMock()
    store.search = AsyncMock(side_effect=RuntimeError("store down"))

    emitted: list[RagEvent] = []

    class RecordingSink:
        async def emit(self, event: RagEvent) -> None:
            emitted.append(event)

    ctx = EventContext(correlation_id="fail-cid", pipeline="retrieval")
    with pytest.raises(VectorStoreError):
        await retrieve_context(
            embedder=embedder,  # type: ignore[arg-type]
            store=store,  # type: ignore[arg-type]
            reranker=None,
            text="q",
            top_k=1,
            event_sink=RecordingSink(),  # type: ignore[arg-type]
            event_context=ctx,
        )

    failed_events = [e for e in emitted if e.name == "retrieval.failed"]
    assert len(failed_events) == 1
    assert failed_events[0].error is not None


@pytest.mark.asyncio
async def test_retrieve_context_payload_does_not_contain_raw_text() -> None:
    """Privacy: retrieval event payloads must NOT include raw query text."""
    from ezrag.core.ports.events import EventContext, RagEvent

    embedder = MagicMock()
    embedder.embed_query = AsyncMock(return_value=[0.1])
    store = MagicMock()
    store.search = AsyncMock(return_value=[])

    emitted: list[RagEvent] = []

    class RecordingSink:
        async def emit(self, event: RagEvent) -> None:
            emitted.append(event)

    ctx = EventContext(correlation_id="priv-cid", pipeline="retrieval")
    secret_query = "my secret medical query"
    await retrieve_context(
        embedder=embedder,  # type: ignore[arg-type]
        store=store,  # type: ignore[arg-type]
        reranker=None,
        text=secret_query,
        top_k=1,
        event_sink=RecordingSink(),  # type: ignore[arg-type]
        event_context=ctx,
    )

    for event in emitted:
        assert secret_query not in event.payload.values(), (
            f"Event '{event.name}' payload contains raw text: {event.payload}"
        )
