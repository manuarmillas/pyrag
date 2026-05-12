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
