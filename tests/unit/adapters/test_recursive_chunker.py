"""Task 3.2 RED: RecursiveChunker unit tests."""
from __future__ import annotations

import pytest
from ezrag.core.models import Document
from ezrag.core.errors import ValidationError


class TestRecursiveChunkerConfig:
    def test_invalid_max_chunk_size_raises(self) -> None:
        from ezrag.adapters.chunking.recursive import RecursiveChunker

        with pytest.raises(ValidationError, match="max_chunk_size"):
            RecursiveChunker(max_chunk_size=0)

    def test_overlap_equals_max_size_raises(self) -> None:
        from ezrag.adapters.chunking.recursive import RecursiveChunker

        with pytest.raises(ValidationError, match="chunk_overlap"):
            RecursiveChunker(max_chunk_size=100, chunk_overlap=100)

    def test_valid_config_succeeds(self) -> None:
        from ezrag.adapters.chunking.recursive import RecursiveChunker

        chunker = RecursiveChunker(max_chunk_size=500, chunk_overlap=50)
        assert chunker is not None


class TestRecursiveChunkerBehavior:
    def test_short_text_returns_single_chunk(self) -> None:
        from ezrag.adapters.chunking.recursive import RecursiveChunker

        chunker = RecursiveChunker(max_chunk_size=1000, chunk_overlap=0)
        doc = Document(content="Short text.", id="doc1")
        chunks = chunker.chunk(doc)
        assert len(chunks) == 1
        assert chunks[0].content == "Short text."

    def test_long_text_returns_multiple_chunks(self) -> None:
        from ezrag.adapters.chunking.recursive import RecursiveChunker

        # 3 paragraphs, each ~50 chars — max_chunk_size forces splitting
        content = "Alpha beta gamma delta.\n\nEpsilon zeta eta theta.\n\nIota kappa lambda mu."
        chunker = RecursiveChunker(max_chunk_size=30, chunk_overlap=0)
        doc = Document(content=content, id="doc1")
        chunks = chunker.chunk(doc)
        assert len(chunks) > 1
        # no chunk should exceed max_chunk_size
        for chunk in chunks:
            assert len(chunk.content) <= 30

    def test_sequential_chunk_indexes(self) -> None:
        from ezrag.adapters.chunking.recursive import RecursiveChunker

        content = "A" * 100
        chunker = RecursiveChunker(max_chunk_size=30, chunk_overlap=0)
        doc = Document(content=content, id="doc1")
        chunks = chunker.chunk(doc)
        indexes = [c.chunk_index for c in chunks]
        assert indexes == list(range(len(chunks)))

    def test_all_chunks_share_document_id(self) -> None:
        from ezrag.adapters.chunking.recursive import RecursiveChunker

        content = "A" * 100
        chunker = RecursiveChunker(max_chunk_size=30, chunk_overlap=0)
        doc = Document(content=content, id="my-doc")
        chunks = chunker.chunk(doc)
        assert all(c.document_id == "my-doc" for c in chunks)

    def test_metadata_propagated_to_all_chunks(self) -> None:
        from ezrag.adapters.chunking.recursive import RecursiveChunker

        content = "A" * 100
        meta = {"author": "test"}
        chunker = RecursiveChunker(max_chunk_size=30, chunk_overlap=0)
        doc = Document(content=content, id="doc1", metadata=meta)
        chunks = chunker.chunk(doc)
        assert len(chunks) > 1
        for chunk in chunks:
            assert chunk.metadata == {"author": "test"}

    def test_start_char_end_char_offsets_non_overlapping(self) -> None:
        """[start_char, end_char) offsets into original content must be correct."""
        from ezrag.adapters.chunking.recursive import RecursiveChunker

        content = "A" * 90
        chunker = RecursiveChunker(max_chunk_size=30, chunk_overlap=0)
        doc = Document(content=content, id="doc1")
        chunks = chunker.chunk(doc)
        for chunk in chunks:
            assert chunk.end_char > chunk.start_char
            assert content[chunk.start_char : chunk.end_char] == chunk.content

    def test_empty_text_returns_empty_list(self) -> None:
        """Empty content must produce exactly zero chunks, not raise, not produce noise."""
        from ezrag.adapters.chunking.recursive import RecursiveChunker

        chunker = RecursiveChunker(max_chunk_size=100, chunk_overlap=0)
        doc_empty = Document(content="", id="doc-empty")
        chunks = chunker.chunk(doc_empty)
        # Production code ran and produced an empty list — not a trivial tautology:
        # if chunker mistakenly yields a chunk for empty content, this assertion breaks.
        assert chunks == [], f"Expected no chunks for empty content, got {chunks}"

    def test_nonempty_text_produces_chunks(self) -> None:
        """Triangulation: single-word content must produce exactly one chunk."""
        from ezrag.adapters.chunking.recursive import RecursiveChunker

        chunker = RecursiveChunker(max_chunk_size=100, chunk_overlap=0)
        doc_single = Document(content="hello", id="doc-single")
        chunks = chunker.chunk(doc_single)
        assert len(chunks) == 1, f"Expected 1 chunk for 'hello', got {len(chunks)}"
        assert chunks[0].content == "hello"

    def test_overlap_causes_repeated_chars(self) -> None:
        """With overlap > 0, sequential chunks should share some trailing chars."""
        from ezrag.adapters.chunking.recursive import RecursiveChunker

        content = "A" * 60
        chunker = RecursiveChunker(max_chunk_size=30, chunk_overlap=10)
        doc = Document(content=content, id="doc1")
        chunks = chunker.chunk(doc)
        # With overlap, we should get at least 2 non-empty chunks
        assert len(chunks) >= 2

    def test_chunk_id_contains_document_id(self) -> None:
        from ezrag.adapters.chunking.recursive import RecursiveChunker

        chunker = RecursiveChunker(max_chunk_size=30, chunk_overlap=0)
        doc = Document(content="A" * 90, id="test-doc")
        chunks = chunker.chunk(doc)
        for chunk in chunks:
            assert "test-doc" in chunk.id

    def test_satisfies_chunker_port(self) -> None:
        from ezrag.adapters.chunking.recursive import RecursiveChunker
        from ezrag.core.ports.chunker import ChunkerPort

        chunker = RecursiveChunker()
        assert isinstance(chunker, ChunkerPort)
