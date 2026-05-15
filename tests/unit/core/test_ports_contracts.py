"""Task 2.1 RED: Port Protocol signatures and hexagonal boundary enforcement."""
import inspect


def test_embedding_port_has_async_embed_documents() -> None:
    from ezrag.core.ports.embeddings import EmbeddingPort

    assert hasattr(EmbeddingPort, "embed_documents")
    assert inspect.iscoroutinefunction(EmbeddingPort.embed_documents)


def test_embedding_port_has_async_embed_query() -> None:
    from ezrag.core.ports.embeddings import EmbeddingPort

    assert hasattr(EmbeddingPort, "embed_query")
    assert inspect.iscoroutinefunction(EmbeddingPort.embed_query)


def test_vector_store_port_has_async_upsert() -> None:
    from ezrag.core.ports.vector_store import VectorStorePort

    assert hasattr(VectorStorePort, "upsert")
    assert inspect.iscoroutinefunction(VectorStorePort.upsert)


def test_vector_store_port_has_async_search() -> None:
    from ezrag.core.ports.vector_store import VectorStorePort

    assert hasattr(VectorStorePort, "search")
    assert inspect.iscoroutinefunction(VectorStorePort.search)


def test_event_sink_port_has_async_emit() -> None:
    from ezrag.core.ports.events import EventSink

    assert hasattr(EventSink, "emit")
    assert inspect.iscoroutinefunction(EventSink.emit)


def test_noop_event_sink_is_callable() -> None:
    from ezrag.core.ports.events import NoopEventSink

    sink = NoopEventSink()
    assert sink is not None


def test_vector_store_search_has_optional_filter_param() -> None:
    """filter: MetadataFilter | None = None must exist and default to None."""
    import inspect

    from ezrag.core.ports.vector_store import VectorStorePort

    sig = inspect.signature(VectorStorePort.search)
    assert "filter" in sig.parameters, "VectorStorePort.search must have a 'filter' parameter"
    param = sig.parameters["filter"]
    assert param.default is None, "filter must default to None"


def test_chunker_port_has_sync_chunk_method() -> None:
    """Task 1.1 RED: ChunkerPort.chunk() must be sync (not async)."""
    from ezrag.core.ports.chunker import ChunkerPort

    assert hasattr(ChunkerPort, "chunk")
    assert not inspect.iscoroutinefunction(ChunkerPort.chunk)


def test_chunker_port_is_runtime_checkable() -> None:
    """ChunkerPort must be usable with isinstance() checks."""
    from ezrag.core.ports.chunker import ChunkerPort

    class ConcreteChunker:
        def chunk(self, document):  # type: ignore[override]
            return []

    assert isinstance(ConcreteChunker(), ChunkerPort)


def test_streaming_generator_port_exists() -> None:
    """StreamingGeneratorPort must exist in core.ports.generator."""
    from ezrag.core.ports.generator import StreamingGeneratorPort  # type: ignore[attr-defined]

    assert StreamingGeneratorPort is not None


def test_streaming_generator_port_has_generate_stream_method() -> None:
    """StreamingGeneratorPort must define generate_stream() as a method."""
    import inspect

    from ezrag.core.ports.generator import StreamingGeneratorPort  # type: ignore[attr-defined]

    assert hasattr(StreamingGeneratorPort, "generate_stream")
    sig = inspect.signature(StreamingGeneratorPort.generate_stream)
    # must accept query: str and context: list[str]
    assert "query" in sig.parameters
    assert "context" in sig.parameters


def test_streaming_generator_port_is_runtime_checkable() -> None:
    """StreamingGeneratorPort must be usable with isinstance() checks."""
    from ezrag.core.ports.generator import StreamingGeneratorPort  # type: ignore[attr-defined]

    class StubStreamingGenerator:
        async def generate_stream(self, query: str, context: list[str]):  # type: ignore[override]
            yield "token"

    assert isinstance(StubStreamingGenerator(), StreamingGeneratorPort)


def test_streaming_generator_port_is_adapter_free() -> None:
    """StreamingGeneratorPort module must not import from ezrag.adapters."""
    import ast
    import pathlib

    generator_file = pathlib.Path("src/ezrag/core/ports/generator.py")
    source = generator_file.read_text()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert "ezrag.adapters" not in node.module, (
                f"generator port imports adapter: {node.module}"
            )


# ──────────────────────────────────────────────────────────────────────────────
# Task 1.1 RED: RagEvent, EventContext, EventSink v2, SafeEventSink contracts
# ──────────────────────────────────────────────────────────────────────────────


def test_rag_event_is_dataclass_with_required_fields() -> None:
    """RagEvent must be a dataclass with name, correlation_id, pipeline, ts, payload."""
    import dataclasses

    from ezrag.core.ports.events import RagEvent

    fields = {f.name for f in dataclasses.fields(RagEvent)}
    assert "name" in fields
    assert "correlation_id" in fields
    assert "pipeline" in fields
    assert "ts" in fields
    assert "payload" in fields


def test_rag_event_optional_fields() -> None:
    """RagEvent must have optional step and error fields."""
    import dataclasses

    from ezrag.core.ports.events import RagEvent

    fields = {f.name: f for f in dataclasses.fields(RagEvent)}
    assert "step" in fields
    assert "error" in fields
    # step and error must default to None
    assert fields["step"].default is None
    assert fields["error"].default is None


def test_rag_event_can_be_constructed_with_required_fields() -> None:
    """RagEvent can be constructed using only required fields."""
    from ezrag.core.ports.events import RagEvent

    event = RagEvent(name="query.started", correlation_id="abc-123", pipeline="query")
    assert event.name == "query.started"
    assert event.correlation_id == "abc-123"
    assert event.pipeline == "query"
    assert event.step is None
    assert event.error is None
    assert isinstance(event.payload, dict)
    assert isinstance(event.ts, float)


def test_event_context_is_dataclass_with_required_fields() -> None:
    """EventContext must have correlation_id, pipeline, and emit_stream_tokens."""
    import dataclasses

    from ezrag.core.ports.events import EventContext

    fields = {f.name for f in dataclasses.fields(EventContext)}
    assert "correlation_id" in fields
    assert "pipeline" in fields
    assert "emit_stream_tokens" in fields


def test_event_context_emit_stream_tokens_defaults_false() -> None:
    """emit_stream_tokens must default to False."""
    import dataclasses

    from ezrag.core.ports.events import EventContext

    fields = {f.name: f for f in dataclasses.fields(EventContext)}
    assert fields["emit_stream_tokens"].default is False


def test_event_sink_protocol_accepts_rag_event_argument() -> None:
    """EventSink.emit must accept a single RagEvent argument."""
    import inspect

    from ezrag.core.ports.events import EventSink

    sig = inspect.signature(EventSink.emit)
    params = list(sig.parameters.keys())
    # self + event
    assert "event" in params
    # must NOT accept (event: str, payload: dict) anymore — only RagEvent
    assert "payload" not in params


def test_event_emitter_class_exists_with_correct_constructor() -> None:
    """EventEmitter must accept sink and context in __init__."""
    import inspect

    from ezrag.core.ports.events import EventEmitter

    sig = inspect.signature(EventEmitter.__init__)
    assert "sink" in sig.parameters
    assert "context" in sig.parameters


def test_event_emitter_has_async_emit_method() -> None:
    """EventEmitter.emit must be async."""
    import inspect

    from ezrag.core.ports.events import EventEmitter

    assert hasattr(EventEmitter, "emit")
    assert inspect.iscoroutinefunction(EventEmitter.emit)


def test_safe_event_sink_swallows_exceptions() -> None:
    """SafeEventSink must catch exceptions raised by wrapped sink."""
    import asyncio

    from ezrag.core.ports.events import RagEvent, SafeEventSink

    class FaultySink:
        async def emit(self, event: RagEvent) -> None:
            raise RuntimeError("sink exploded")

    safe = SafeEventSink(FaultySink())
    event = RagEvent(name="x", correlation_id="id", pipeline="test")
    # Must not raise
    asyncio.run(safe.emit(event))


def test_safe_event_sink_passes_event_to_wrapped_sink() -> None:
    """SafeEventSink must pass the exact RagEvent to the underlying sink."""
    import asyncio

    from ezrag.core.ports.events import RagEvent, SafeEventSink

    received: list[RagEvent] = []

    class RecordingSink:
        async def emit(self, event: RagEvent) -> None:
            received.append(event)

    safe = SafeEventSink(RecordingSink())
    event = RagEvent(name="test.event", correlation_id="cid", pipeline="test")
    asyncio.run(safe.emit(event))
    assert len(received) == 1
    assert received[0] is event


def test_noop_event_sink_accepts_rag_event() -> None:
    """NoopEventSink.emit must accept a RagEvent argument."""
    import asyncio

    from ezrag.core.ports.events import NoopEventSink, RagEvent

    sink = NoopEventSink()
    event = RagEvent(name="noop.test", correlation_id="x", pipeline="noop")
    # Must not raise
    asyncio.run(sink.emit(event))


def test_core_ports_do_not_import_adapters() -> None:
    """Core boundary: ezrag.core must NOT import ezrag.adapters."""
    import ast
    import pathlib

    core_dir = pathlib.Path("src/ezrag/core")
    violations = []
    for py_file in core_dir.rglob("*.py"):
        source = py_file.read_text()
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                module = ""
                if isinstance(node, ast.ImportFrom) and node.module:
                    module = node.module
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if "ezrag.adapters" in alias.name:
                            violations.append(f"{py_file}: imports {alias.name}")
                if "ezrag.adapters" in module:
                    violations.append(f"{py_file}: imports {module}")

    assert violations == [], f"Core imports adapters (hexagonal violation): {violations}"
