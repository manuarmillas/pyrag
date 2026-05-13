"""Task 3.1 RED: PassthroughChunker unit tests."""
from __future__ import annotations

from pyrag.core.models import Document


class TestPassthroughChunker:
    def test_returns_single_chunk(self) -> None:
        from pyrag.adapters.chunking.passthrough import PassthroughChunker

        chunker = PassthroughChunker()
        doc = Document(content="Hello world", id="doc1")
        chunks = chunker.chunk(doc)
        assert len(chunks) == 1

    def test_chunk_index_is_zero(self) -> None:
        from pyrag.adapters.chunking.passthrough import PassthroughChunker

        chunker = PassthroughChunker()
        doc = Document(content="Hello world", id="doc1")
        chunks = chunker.chunk(doc)
        assert chunks[0].chunk_index == 0

    def test_chunk_content_equals_document_content(self) -> None:
        from pyrag.adapters.chunking.passthrough import PassthroughChunker

        chunker = PassthroughChunker()
        doc = Document(content="Full document text.", id="doc1")
        chunks = chunker.chunk(doc)
        assert chunks[0].content == "Full document text."

    def test_chunk_shares_document_id(self) -> None:
        from pyrag.adapters.chunking.passthrough import PassthroughChunker

        chunker = PassthroughChunker()
        doc = Document(content="Some text", id="my-doc-id")
        chunks = chunker.chunk(doc)
        assert chunks[0].document_id == "my-doc-id"

    def test_chunk_offsets_span_full_content(self) -> None:
        from pyrag.adapters.chunking.passthrough import PassthroughChunker

        chunker = PassthroughChunker()
        content = "Hello world"
        doc = Document(content=content, id="doc1")
        chunks = chunker.chunk(doc)
        assert chunks[0].start_char == 0
        assert chunks[0].end_char == len(content)

    def test_chunk_copies_metadata(self) -> None:
        from pyrag.adapters.chunking.passthrough import PassthroughChunker

        chunker = PassthroughChunker()
        meta = {"source": "test", "page": 1}
        doc = Document(content="Text with metadata", id="doc1", metadata=meta)
        chunks = chunker.chunk(doc)
        assert chunks[0].metadata == {"source": "test", "page": 1}
        # mutation safety: modifying chunk metadata doesn't affect document
        chunks[0].metadata["extra"] = "added"  # type: ignore[index]
        assert "extra" not in meta

    def test_chunk_id_is_deterministic(self) -> None:
        from pyrag.adapters.chunking.passthrough import PassthroughChunker

        chunker = PassthroughChunker()
        doc = Document(content="Text", id="doc-abc")
        chunks1 = chunker.chunk(doc)
        chunks2 = chunker.chunk(doc)
        assert chunks1[0].id == chunks2[0].id
        assert "doc-abc" in chunks1[0].id

    def test_doc_without_id_gets_assigned_document_id(self) -> None:
        from pyrag.adapters.chunking.passthrough import PassthroughChunker

        chunker = PassthroughChunker()
        doc = Document(content="Text without id")
        chunks = chunker.chunk(doc)
        assert chunks[0].document_id != ""
        assert chunks[0].document_id is not None

    def test_passthrough_satisfies_chunker_port(self) -> None:
        from pyrag.adapters.chunking.passthrough import PassthroughChunker
        from pyrag.core.ports.chunker import ChunkerPort

        chunker = PassthroughChunker()
        assert isinstance(chunker, ChunkerPort)
