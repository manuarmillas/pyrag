"""Integration tests for GeneratePipeline and RAGClient.generate()."""
import pytest


@pytest.mark.asyncio
async def test_generate_happy_path() -> None:
    """Successful generation returns GenerateResult with query, answer, sources, namespace."""
    from pyrag import RAGClient
    from pyrag.core.models import Document, GenerateResult  # type: ignore[attr-defined]

    class StubGenerator:
        async def generate(self, query: str, context: list[str]) -> str:
            return f"Answer for: {query}"

    client = RAGClient(generator=StubGenerator())  # type: ignore[arg-type]
    await client.ingest([Document(content="RAG is retrieval-augmented generation.", id="d1")])

    result = await client.generate("what is RAG?")  # type: ignore[attr-defined]
    assert isinstance(result, GenerateResult)
    assert result.query == "what is RAG?"
    assert result.answer == "Answer for: what is RAG?"
    assert len(result.sources) >= 1
    assert result.namespace is None


@pytest.mark.asyncio
async def test_generate_namespace_propagation() -> None:
    """Namespace is passed to retrieval and returned in GenerateResult."""
    from pyrag import RAGClient
    from pyrag.core.models import Document

    class StubGenerator:
        async def generate(self, query: str, context: list[str]) -> str:
            return "answer"

    client = RAGClient(generator=StubGenerator())  # type: ignore[arg-type]
    await client.ingest([Document(content="Content in ns-a.", id="a1")], namespace="ns-a")

    result = await client.generate("content", namespace="ns-a")  # type: ignore[attr-defined]
    assert result.namespace == "ns-a"


@pytest.mark.asyncio
async def test_generate_fail_fast_without_generator() -> None:
    """GeneratePipeline raises PipelineError before retrieval when no generator configured."""
    from pyrag import RAGClient
    from pyrag.core.errors import PipelineError

    client = RAGClient()  # no generator
    with pytest.raises(PipelineError, match="generator"):
        await client.generate("any query")  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_generate_empty_context_still_calls_generator() -> None:
    """Generator is called with empty context when no chunks match the query."""
    from pyrag import RAGClient

    calls: list[tuple[str, list[str]]] = []

    class RecordingGenerator:
        async def generate(self, query: str, context: list[str]) -> str:
            calls.append((query, context))
            return "no context answer"

    client = RAGClient(generator=RecordingGenerator())  # type: ignore[arg-type]
    # No ingested docs → empty context

    result = await client.generate("unknown topic", namespace="ns-empty")  # type: ignore[attr-defined]
    assert len(calls) == 1
    assert calls[0][0] == "unknown topic"
    assert calls[0][1] == []
    assert result.answer == "no context answer"
    assert result.sources == []


@pytest.mark.asyncio
async def test_generate_wraps_generator_exception_in_generation_error() -> None:
    """GenerationError is raised when the generator adapter throws."""
    from pyrag import RAGClient, GenerationError  # type: ignore[attr-defined]

    class FailingGenerator:
        async def generate(self, query: str, context: list[str]) -> str:
            raise RuntimeError("API timeout")

    client = RAGClient(generator=FailingGenerator())  # type: ignore[arg-type]

    with pytest.raises(GenerationError, match="API timeout"):
        await client.generate("query that fails")  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_generate_emits_lifecycle_events() -> None:
    """generate.started and generate.completed events are emitted in order."""
    from pyrag import RAGClient
    from pyrag.core.models import Document

    emitted: list[tuple[str, object]] = []

    class CapturingEventSink:
        async def emit(self, event: str, payload: object) -> None:
            emitted.append((event, payload))

    class StubGenerator:
        async def generate(self, query: str, context: list[str]) -> str:
            return "answer"

    client = RAGClient(
        generator=StubGenerator(),  # type: ignore[arg-type]
        event_sink=CapturingEventSink(),  # type: ignore[arg-type]
    )
    await client.ingest([Document(content="Content.", id="d1")])
    await client.generate("query")  # type: ignore[attr-defined]

    event_names = [e[0] for e in emitted]
    assert "generate.started" in event_names
    assert "generate.completed" in event_names
    started_idx = event_names.index("generate.started")
    completed_idx = event_names.index("generate.completed")
    assert started_idx < completed_idx
