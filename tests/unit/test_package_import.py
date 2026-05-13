"""Task 1.1 RED: top-level pyrag import and installability checks."""
import importlib.metadata


def test_pyrag_importable() -> None:
    import pyrag  # noqa: F401


def test_pyrag_has_version() -> None:
    version = importlib.metadata.version("pyrag")
    assert version != ""


def test_pyrag_exports_ragclient() -> None:
    from pyrag import RAGClient  # noqa: F401

    assert RAGClient is not None


def test_pyrag_exports_core_models() -> None:
    from pyrag import Document, Chunk, Vector, SearchResult, QueryResult  # noqa: F401

    assert Document is not None
    assert Chunk is not None
    assert Vector is not None
    assert SearchResult is not None
    assert QueryResult is not None


def test_pyrag_exports_core_errors() -> None:
    from pyrag import PyRAGError, ValidationError, EmbeddingError, VectorStoreError, PipelineError  # noqa: F401

    assert issubclass(ValidationError, PyRAGError)
    assert issubclass(EmbeddingError, PyRAGError)
    assert issubclass(VectorStoreError, PyRAGError)
    assert issubclass(PipelineError, PyRAGError)


# ---------------------------------------------------------------------------
# Task 1.4 — Regression: pyrag exports rag; deep adapter imports still work
# ---------------------------------------------------------------------------


def test_pyrag_exports_rag_factory() -> None:
    from pyrag import rag  # noqa: F401

    assert rag is not None


def test_ragclient_deep_import_still_works() -> None:
    from pyrag.facade import RAGClient  # noqa: F401

    assert RAGClient is not None


def test_deep_openai_embedder_import_still_works() -> None:
    from pyrag.adapters.embeddings.openai import OpenAIEmbedder  # noqa: F401

    assert OpenAIEmbedder is not None


def test_deep_inmemoryvectorstore_import_still_works() -> None:
    from pyrag.adapters.stores.memory import InMemoryVectorStore  # noqa: F401

    assert InMemoryVectorStore is not None
