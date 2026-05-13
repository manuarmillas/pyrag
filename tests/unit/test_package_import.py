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


# ---------------------------------------------------------------------------
# Task 1.1 — Beta Quality Gates: GenerateResult and GenerationError exports
# ---------------------------------------------------------------------------


def test_pyrag_exports_generate_result() -> None:
    """Spec: GenerateResult Public Export — from pyrag import GenerateResult must succeed."""
    from pyrag import GenerateResult  # noqa: F401

    assert GenerateResult is not None


def test_generate_result_is_correct_class() -> None:
    """Triangulation: GenerateResult has query, answer, sources fields (not just any object)."""
    from pyrag import GenerateResult

    result = GenerateResult(query="q", answer="a", sources=[])
    assert result.query == "q"
    assert result.answer == "a"
    assert result.sources == []


def test_pyrag_exports_generation_error() -> None:
    """Spec: GenerationError Public Export — must be exported and be a subclass of PyRAGError."""
    from pyrag import GenerationError, PyRAGError  # noqa: F401

    assert GenerationError is not None
    assert issubclass(GenerationError, PyRAGError)


def test_generation_error_is_raised_in_generate_pipeline() -> None:
    """Spec: GenerationError must have an explicit, testable path that raises it.

    Triangulation: GenerationError is raised (not just defined) when generator fails.
    This proves GenerationError is NOT dead code in the public API surface.
    """
    import asyncio
    from pyrag import RAGClient, GenerationError

    class BoomGenerator:
        async def generate(self, query: str, context: list[str]) -> str:
            raise RuntimeError("boom")

    client = RAGClient(generator=BoomGenerator())  # type: ignore[arg-type]

    async def _run() -> None:
        await client.generate("q")  # type: ignore[attr-defined]

    with pytest.raises(GenerationError):
        asyncio.run(_run())


import pytest  # noqa: E402 — needed for pytest.raises in functions above
