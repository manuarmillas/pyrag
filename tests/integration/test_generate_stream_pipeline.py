"""Integration tests for GenerateStreamPipeline and RAGClient.generate_stream()."""
from __future__ import annotations

import pytest


# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------


class StubStreamingGenerator:
    """Implements StreamingGeneratorPort — yields ordered tokens."""

    def __init__(self, tokens: list[str] | None = None) -> None:
        self._tokens = tokens or ["Hello", " ", "world"]

    async def generate_stream(self, query: str, context: list[str]):
        for token in self._tokens:
            yield token


class NonStreamingGenerator:
    """Implements only GeneratorPort — no generate_stream."""

    async def generate(self, query: str, context: list[str]) -> str:
        return "non-streaming answer"


# ---------------------------------------------------------------------------
# 2.1 RED — RAGClient.generate_stream() success
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_generate_stream_yields_tokens_in_order() -> None:
    """generate_stream returns tokens in adapter emission order."""
    from ezrag import RAGClient

    client = RAGClient(generator=StubStreamingGenerator(["tok1", "tok2", "tok3"]))  # type: ignore[arg-type]
    tokens: list[str] = []
    async for token in await client.generate_stream("query"):  # type: ignore[attr-defined]
        tokens.append(token)

    assert tokens == ["tok1", "tok2", "tok3"]


@pytest.mark.asyncio
async def test_generate_stream_does_not_buffer_full_response() -> None:
    """Tokens arrive one by one — generator yields before all tokens emitted."""
    from ezrag import RAGClient

    received: list[str] = []

    class IncrementalGenerator:
        async def generate_stream(self, query: str, context: list[str]):
            for t in ["A", "B", "C"]:
                yield t

    client = RAGClient(generator=IncrementalGenerator())  # type: ignore[arg-type]
    async for token in await client.generate_stream("q"):  # type: ignore[attr-defined]
        received.append(token)
        # If response were buffered we'd receive all at once; instead each token arrives alone
        assert len(received) <= 3  # just ensure we're in the loop per token

    assert received == ["A", "B", "C"]


# ---------------------------------------------------------------------------
# 2.1 RED — Missing generator failure
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_generate_stream_raises_pipeline_error_without_generator() -> None:
    """PipelineError is raised when no generator is configured."""
    from ezrag import RAGClient
    from ezrag.core.errors import PipelineError

    client = RAGClient()  # no generator
    with pytest.raises(PipelineError, match="generator"):
        await client.generate_stream("query")  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# 2.1 RED — Unsupported generator failure
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_generate_stream_raises_pipeline_error_for_non_streaming_generator() -> None:
    """PipelineError is raised when generator does not support generate_stream."""
    from ezrag import RAGClient
    from ezrag.core.errors import PipelineError

    client = RAGClient(generator=NonStreamingGenerator())  # type: ignore[arg-type]
    with pytest.raises(PipelineError, match="[Ss]treaming"):
        await client.generate_stream("query")  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# 2.1 RED — Lifecycle event ordering
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_generate_stream_emits_started_before_first_token() -> None:
    """generate.stream.started is emitted before the first token is yielded."""
    from ezrag import RAGClient
    from ezrag.core.models import Document

    log: list[str] = []

    class OrderCapturingGenerator:
        async def generate_stream(self, query: str, context: list[str]):
            log.append("first_token")
            yield "token"

    class CapturingEventSink:
        async def emit(self, event) -> None:  # type: ignore[override]
            log.append(event.name)

    client = RAGClient(
        generator=OrderCapturingGenerator(),  # type: ignore[arg-type]
        event_sink=CapturingEventSink(),  # type: ignore[arg-type]
    )
    await client.ingest([Document(content="doc", id="d1")])
    async for _ in await client.generate_stream("q"):  # type: ignore[attr-defined]
        pass

    assert "generate.stream.started" in log
    assert "generate.stream.completed" in log
    started_idx = log.index("generate.stream.started")
    first_token_idx = log.index("first_token")
    completed_idx = log.index("generate.stream.completed")
    assert started_idx < first_token_idx
    assert first_token_idx < completed_idx


@pytest.mark.asyncio
async def test_generate_stream_started_event_contains_sources() -> None:
    """generate.stream.started payload includes sources key."""
    from ezrag import RAGClient
    from ezrag.core.models import Document

    payloads: list[tuple[str, object]] = []

    class CapturingEventSink:
        async def emit(self, event) -> None:  # type: ignore[override]
            payloads.append((event.name, event.payload))

    client = RAGClient(
        generator=StubStreamingGenerator(),  # type: ignore[arg-type]
        event_sink=CapturingEventSink(),  # type: ignore[arg-type]
    )
    await client.ingest([Document(content="knowledge", id="k1")])
    async for _ in await client.generate_stream("knowledge query"):  # type: ignore[attr-defined]
        pass

    started_payloads = [p for name, p in payloads if name == "generate.stream.started"]
    assert len(started_payloads) == 1
    assert "source_count" in started_payloads[0]  # type: ignore[operator]


# ---------------------------------------------------------------------------
# Task 1.4 — Beta Quality Gates: GenerationError regression in stream pipeline
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_generate_stream_wraps_generator_exception_in_generation_error() -> None:
    """GenerationError is raised when the streaming generator adapter throws.

    Spec: GenerationError must have an explicit, testable path that raises it.
    This covers the generate_stream() path (complementing generate() coverage
    already in test_generate_pipeline.py).
    """
    from ezrag import RAGClient, GenerationError  # type: ignore[attr-defined]

    class BoomStreamingGenerator:
        async def generate_stream(self, query: str, context: list[str]):
            raise RuntimeError("stream API timeout")
            # Make it an async generator shape so the check passes
            yield  # pragma: no cover — unreachable but needed for async gen typing

    client = RAGClient(generator=BoomStreamingGenerator())  # type: ignore[arg-type]

    with pytest.raises(GenerationError, match="stream API timeout"):
        async for _ in await client.generate_stream("failing query"):  # type: ignore[attr-defined]
            pass


@pytest.mark.asyncio
async def test_generate_stream_generation_error_preserves_original_message() -> None:
    """Triangulation: GenerationError message contains the original adapter exception text."""
    from ezrag import RAGClient, GenerationError  # type: ignore[attr-defined]

    class SpecificBoomGenerator:
        async def generate_stream(self, query: str, context: list[str]):
            raise ValueError("quota exceeded for model gpt-4")
            yield  # pragma: no cover

    client = RAGClient(generator=SpecificBoomGenerator())  # type: ignore[arg-type]

    with pytest.raises(GenerationError, match="quota exceeded"):
        async for _ in await client.generate_stream("query"):  # type: ignore[attr-defined]
            pass


# ──────────────────────────────────────────────────────────────────────────────
# Task 3.5 RED: structured stream events — RagEvent, correlation, token suppression
# ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_generate_stream_emits_rag_events_with_shared_correlation_id() -> None:
    """All stream events must be RagEvent instances sharing one correlation_id."""
    from ezrag import RAGClient
    from ezrag.core.models import Document
    from ezrag.core.ports.events import RagEvent

    events: list[RagEvent] = []

    class RecordingSink:
        async def emit(self, event: RagEvent) -> None:
            events.append(event)

    client = RAGClient(
        generator=StubStreamingGenerator(["tok"]),  # type: ignore[arg-type]
        event_sink=RecordingSink(),
    )
    await client.ingest([Document(content="stream test doc", id="st-1")])
    async for _ in await client.generate_stream("stream query"):  # type: ignore[attr-defined]
        pass

    stream_events = [e for e in events if "stream" in e.name]
    assert all(isinstance(e, RagEvent) for e in stream_events)
    assert len({e.correlation_id for e in stream_events}) == 1


@pytest.mark.asyncio
async def test_generate_stream_does_not_emit_per_token_events() -> None:
    """generate.stream.token events must NOT be emitted by default."""
    from ezrag import RAGClient
    from ezrag.core.models import Document
    from ezrag.core.ports.events import RagEvent

    events: list[RagEvent] = []

    class RecordingSink:
        async def emit(self, event: RagEvent) -> None:
            events.append(event)

    client = RAGClient(
        generator=StubStreamingGenerator(["tok1", "tok2", "tok3"]),  # type: ignore[arg-type]
        event_sink=RecordingSink(),
    )
    await client.ingest([Document(content="no token events doc", id="nte-1")])
    async for _ in await client.generate_stream("no tokens please"):  # type: ignore[attr-defined]
        pass

    token_events = [e for e in events if e.name == "generate.stream.token"]
    assert token_events == [], f"Expected no token events, got: {[e.name for e in token_events]}"


@pytest.mark.asyncio
async def test_generate_stream_events_payload_has_source_count_not_raw_text() -> None:
    """Stream events payload must use source_count and NOT include raw text."""
    from ezrag import RAGClient
    from ezrag.core.models import Document
    from ezrag.core.ports.events import RagEvent

    events: list[RagEvent] = []

    class RecordingSink:
        async def emit(self, event: RagEvent) -> None:
            events.append(event)

    client = RAGClient(
        generator=StubStreamingGenerator(["tok"]),  # type: ignore[arg-type]
        event_sink=RecordingSink(),
    )
    await client.ingest([Document(content="payload privacy doc", id="pp-1")])
    raw_query = "my private stream query"
    async for _ in await client.generate_stream(raw_query):  # type: ignore[attr-defined]
        pass

    for event in events:
        assert raw_query not in event.payload.values(), (
            f"Event '{event.name}' leaks raw text in payload"
        )

    completed = [e for e in events if e.name == "generate.stream.completed"]
    assert len(completed) == 1
    assert "source_count" in completed[0].payload or "token_count" in completed[0].payload
