"""Task 2.1 RED: Port Protocol signatures and hexagonal boundary enforcement."""
import inspect


def test_embedding_port_has_async_embed_documents() -> None:
    from pyrag.core.ports.embeddings import EmbeddingPort

    assert hasattr(EmbeddingPort, "embed_documents")
    assert inspect.iscoroutinefunction(EmbeddingPort.embed_documents)


def test_embedding_port_has_async_embed_query() -> None:
    from pyrag.core.ports.embeddings import EmbeddingPort

    assert hasattr(EmbeddingPort, "embed_query")
    assert inspect.iscoroutinefunction(EmbeddingPort.embed_query)


def test_vector_store_port_has_async_upsert() -> None:
    from pyrag.core.ports.vector_store import VectorStorePort

    assert hasattr(VectorStorePort, "upsert")
    assert inspect.iscoroutinefunction(VectorStorePort.upsert)


def test_vector_store_port_has_async_search() -> None:
    from pyrag.core.ports.vector_store import VectorStorePort

    assert hasattr(VectorStorePort, "search")
    assert inspect.iscoroutinefunction(VectorStorePort.search)


def test_event_sink_port_has_async_emit() -> None:
    from pyrag.core.ports.events import EventSink

    assert hasattr(EventSink, "emit")
    assert inspect.iscoroutinefunction(EventSink.emit)


def test_noop_event_sink_is_callable() -> None:
    from pyrag.core.ports.events import NoopEventSink

    sink = NoopEventSink()
    assert sink is not None


def test_vector_store_search_has_optional_filter_param() -> None:
    """filter: MetadataFilter | None = None must exist and default to None."""
    import inspect

    from pyrag.core.ports.vector_store import VectorStorePort

    sig = inspect.signature(VectorStorePort.search)
    assert "filter" in sig.parameters, "VectorStorePort.search must have a 'filter' parameter"
    param = sig.parameters["filter"]
    assert param.default is None, "filter must default to None"


def test_chunker_port_has_sync_chunk_method() -> None:
    """Task 1.1 RED: ChunkerPort.chunk() must be sync (not async)."""
    from pyrag.core.ports.chunker import ChunkerPort

    assert hasattr(ChunkerPort, "chunk")
    assert not inspect.iscoroutinefunction(ChunkerPort.chunk)


def test_chunker_port_is_runtime_checkable() -> None:
    """ChunkerPort must be usable with isinstance() checks."""
    from pyrag.core.ports.chunker import ChunkerPort

    class ConcreteChunker:
        def chunk(self, document):  # type: ignore[override]
            return []

    assert isinstance(ConcreteChunker(), ChunkerPort)


def test_streaming_generator_port_exists() -> None:
    """StreamingGeneratorPort must exist in core.ports.generator."""
    from pyrag.core.ports.generator import StreamingGeneratorPort  # type: ignore[attr-defined]

    assert StreamingGeneratorPort is not None


def test_streaming_generator_port_has_generate_stream_method() -> None:
    """StreamingGeneratorPort must define generate_stream() as a method."""
    import inspect

    from pyrag.core.ports.generator import StreamingGeneratorPort  # type: ignore[attr-defined]

    assert hasattr(StreamingGeneratorPort, "generate_stream")
    sig = inspect.signature(StreamingGeneratorPort.generate_stream)
    # must accept query: str and context: list[str]
    assert "query" in sig.parameters
    assert "context" in sig.parameters


def test_streaming_generator_port_is_runtime_checkable() -> None:
    """StreamingGeneratorPort must be usable with isinstance() checks."""
    from pyrag.core.ports.generator import StreamingGeneratorPort  # type: ignore[attr-defined]

    class StubStreamingGenerator:
        async def generate_stream(self, query: str, context: list[str]):  # type: ignore[override]
            yield "token"

    assert isinstance(StubStreamingGenerator(), StreamingGeneratorPort)


def test_streaming_generator_port_is_adapter_free() -> None:
    """StreamingGeneratorPort module must not import from pyrag.adapters."""
    import ast
    import pathlib

    generator_file = pathlib.Path("src/pyrag/core/ports/generator.py")
    source = generator_file.read_text()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert "pyrag.adapters" not in node.module, (
                f"generator port imports adapter: {node.module}"
            )


def test_core_ports_do_not_import_adapters() -> None:
    """Core boundary: pyrag.core must NOT import pyrag.adapters."""
    import ast
    import pathlib

    core_dir = pathlib.Path("src/pyrag/core")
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
                        if "pyrag.adapters" in alias.name:
                            violations.append(f"{py_file}: imports {alias.name}")
                if "pyrag.adapters" in module:
                    violations.append(f"{py_file}: imports {module}")

    assert violations == [], f"Core imports adapters (hexagonal violation): {violations}"
