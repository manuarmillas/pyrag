"""Markdown chunker adapter — RED tests (tasks 1.1–1.4)."""
from __future__ import annotations

import pytest
from ezrag.core.models import Document
from ezrag.core.errors import ValidationError
from ezrag.core.ports.chunker import ChunkerPort


# ---------------------------------------------------------------------------
# Task 1.1 — Config validation
# ---------------------------------------------------------------------------


class TestMarkdownChunkerConfig:
    def test_invalid_max_chunk_size_raises(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        with pytest.raises(ValidationError, match="max_chunk_size"):
            MarkdownChunker(max_chunk_size=0)

    def test_overlap_equals_max_size_raises(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        with pytest.raises(ValidationError, match="chunk_overlap"):
            MarkdownChunker(max_chunk_size=100, chunk_overlap=100)

    def test_valid_config_succeeds(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        chunker = MarkdownChunker(max_chunk_size=500, chunk_overlap=0)
        assert isinstance(chunker, MarkdownChunker)

    def test_default_config_matches_recursive_chunker_defaults(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker
        from ezrag.adapters.chunking.recursive import RecursiveChunker

        md = MarkdownChunker()
        rc = RecursiveChunker()
        # Both should have the same default max_chunk_size
        assert md._max_chunk_size == rc._max_chunk_size


# ---------------------------------------------------------------------------
# Task 1.2 — ATX headings and paragraphs
# ---------------------------------------------------------------------------


class TestMarkdownHeadingsAndParagraphs:
    HEADING_DOC = "# Title\n\nSome paragraph text.\n"

    def test_heading_block_type(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        doc = Document(content=self.HEADING_DOC, id="d1")
        chunks = MarkdownChunker().chunk(doc)
        heading_chunks = [c for c in chunks if c.metadata and c.metadata.get("block_type") == "heading"]
        assert len(heading_chunks) == 1

    def test_heading_level_and_text(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        doc = Document(content=self.HEADING_DOC, id="d1")
        chunks = MarkdownChunker().chunk(doc)
        h = next(c for c in chunks if c.metadata and c.metadata.get("block_type") == "heading")
        assert h.metadata is not None
        assert h.metadata["heading_level"] == 1
        assert h.metadata["heading_text"] == "Title"

    def test_paragraph_block_type(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        doc = Document(content=self.HEADING_DOC, id="d1")
        chunks = MarkdownChunker().chunk(doc)
        para_chunks = [c for c in chunks if c.metadata and c.metadata.get("block_type") == "paragraph"]
        assert len(para_chunks) == 1
        assert para_chunks[0].content == "Some paragraph text."

    def test_block_order_heading_before_paragraph(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        doc = Document(content=self.HEADING_DOC, id="d1")
        chunks = MarkdownChunker().chunk(doc)
        assert len(chunks) == 2
        assert chunks[0].metadata is not None
        assert chunks[0].metadata["block_type"] == "heading"
        assert chunks[1].metadata is not None
        assert chunks[1].metadata["block_type"] == "paragraph"

    def test_heading_offset_round_trip(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        doc = Document(content=self.HEADING_DOC, id="d1")
        chunks = MarkdownChunker().chunk(doc)
        for chunk in chunks:
            assert doc.content[chunk.start_char : chunk.end_char] == chunk.content

    def test_h2_heading_level(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        doc = Document(content="## Section Two\n\nParagraph.\n", id="d2")
        chunks = MarkdownChunker().chunk(doc)
        h = next(c for c in chunks if c.metadata and c.metadata.get("block_type") == "heading")
        assert h.metadata is not None
        assert h.metadata["heading_level"] == 2
        assert h.metadata["heading_text"] == "Section Two"

    def test_blank_line_separates_paragraphs(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        content = "First paragraph.\n\nSecond paragraph.\n"
        doc = Document(content=content, id="d3")
        chunks = MarkdownChunker().chunk(doc)
        paragraphs = [c for c in chunks if c.metadata and c.metadata.get("block_type") == "paragraph"]
        assert len(paragraphs) == 2
        assert paragraphs[0].content == "First paragraph."
        assert paragraphs[1].content == "Second paragraph."

    def test_hash_without_space_is_paragraph(self) -> None:
        """##no-space must NOT be treated as a heading — it is paragraph text."""
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        doc = Document(content="##no-space\n\nReal content.\n", id="d4")
        chunks = MarkdownChunker().chunk(doc)
        headings = [c for c in chunks if c.metadata and c.metadata.get("block_type") == "heading"]
        assert len(headings) == 0

    def test_sequential_chunk_indexes(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        doc = Document(content=self.HEADING_DOC, id="d1")
        chunks = MarkdownChunker().chunk(doc)
        assert [c.chunk_index for c in chunks] == list(range(len(chunks)))

    def test_document_id_propagated(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        doc = Document(content=self.HEADING_DOC, id="my-doc")
        chunks = MarkdownChunker().chunk(doc)
        assert all(c.document_id == "my-doc" for c in chunks)


# ---------------------------------------------------------------------------
# Task 1.3 — Fenced code blocks and unsupported markdown
# ---------------------------------------------------------------------------


class TestMarkdownCodeAndUnsupported:
    BACKTICK_FENCE = "```python\nprint('hi')\n```\n"
    TILDE_FENCE = "~~~\nsome code\n~~~\n"
    NO_LANG_FENCE = "```\nno language\n```\n"

    def test_backtick_fence_block_type(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        doc = Document(content=self.BACKTICK_FENCE, id="c1")
        chunks = MarkdownChunker().chunk(doc)
        assert len(chunks) == 1
        assert chunks[0].metadata is not None
        assert chunks[0].metadata["block_type"] == "code"

    def test_backtick_fence_language(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        doc = Document(content=self.BACKTICK_FENCE, id="c1")
        chunks = MarkdownChunker().chunk(doc)
        assert chunks[0].metadata is not None
        assert chunks[0].metadata.get("language") == "python"

    def test_tilde_fence_block_type(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        doc = Document(content=self.TILDE_FENCE, id="c2")
        chunks = MarkdownChunker().chunk(doc)
        assert chunks[0].metadata is not None
        assert chunks[0].metadata["block_type"] == "code"

    def test_no_language_fence_no_language_key(self) -> None:
        """Fences without language info string must NOT set 'language' metadata."""
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        doc = Document(content=self.NO_LANG_FENCE, id="c3")
        chunks = MarkdownChunker().chunk(doc)
        assert chunks[0].metadata is not None
        assert "language" not in chunks[0].metadata

    def test_code_block_offset_round_trip(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        doc = Document(content=self.BACKTICK_FENCE, id="c1")
        chunks = MarkdownChunker().chunk(doc)
        for chunk in chunks:
            assert doc.content[chunk.start_char : chunk.end_char] == chunk.content

    def test_setext_heading_treated_as_paragraph(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        content = "Title\n=====\n\nParagraph.\n"
        doc = Document(content=content, id="s1")
        chunks = MarkdownChunker().chunk(doc)
        headings = [c for c in chunks if c.metadata and c.metadata.get("block_type") == "heading"]
        assert len(headings) == 0

    def test_list_text_treated_as_paragraph(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        content = "- item one\n- item two\n"
        doc = Document(content=content, id="l1")
        chunks = MarkdownChunker().chunk(doc)
        assert len(chunks) == 1
        assert chunks[0].metadata is not None
        assert chunks[0].metadata["block_type"] == "paragraph"

    def test_table_text_treated_as_paragraph(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        content = "| a | b |\n|---|---|\n| 1 | 2 |\n"
        doc = Document(content=content, id="t1")
        chunks = MarkdownChunker().chunk(doc)
        assert len(chunks) == 1
        assert chunks[0].metadata is not None
        assert chunks[0].metadata["block_type"] == "paragraph"

    def test_empty_document_returns_empty_list(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        doc = Document(content="", id="e1")
        chunks = MarkdownChunker().chunk(doc)
        assert chunks == []

    def test_blank_only_document_returns_empty_list(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        doc = Document(content="   \n\n   \n", id="e2")
        chunks = MarkdownChunker().chunk(doc)
        assert chunks == []


# ---------------------------------------------------------------------------
# Task 1.4 — Fallback, fresh metadata, port compliance, package export
# ---------------------------------------------------------------------------


class TestMarkdownFallbackAndExports:
    def test_oversized_paragraph_splits_into_multiple_chunks(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        # Single paragraph, no blank lines, bigger than max_chunk_size
        big_para = "word " * 300  # ~1500 chars
        doc = Document(content=big_para.strip(), id="big1")
        chunker = MarkdownChunker(max_chunk_size=100, chunk_overlap=0)
        chunks = chunker.chunk(doc)
        assert len(chunks) > 1
        for c in chunks:
            assert len(c.content) <= 100

    def test_fallback_offsets_rebase_to_original_document(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        big_para = "word " * 300
        content = big_para.strip()
        doc = Document(content=content, id="big1")
        chunker = MarkdownChunker(max_chunk_size=100, chunk_overlap=0)
        chunks = chunker.chunk(doc)
        for c in chunks:
            assert doc.content[c.start_char : c.end_char] == c.content

    def test_oversized_code_block_splits_into_multiple_chunks(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        big_code = "x = 1\n" * 200  # ~1200 chars
        content = f"```python\n{big_code}```\n"
        doc = Document(content=content, id="big2")
        chunker = MarkdownChunker(max_chunk_size=50, chunk_overlap=0)
        chunks = chunker.chunk(doc)
        assert len(chunks) > 1

    def test_metadata_dicts_are_independent_per_chunk(self) -> None:
        """Each chunk must have its own metadata dict — no shared mutable state."""
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        content = "# H1\n\nParagraph.\n"
        doc = Document(content=content, id="meta1")
        chunks = MarkdownChunker().chunk(doc)
        assert len(chunks) == 2
        # Mutating one chunk's metadata must not affect the other
        chunks[0].metadata["injected"] = True  # type: ignore[index]
        assert "injected" not in chunks[1].metadata  # type: ignore[operator]

    def test_original_document_metadata_propagated(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        content = "# H1\n\nParagraph.\n"
        doc = Document(content=content, id="meta2", metadata={"source": "wiki"})
        chunks = MarkdownChunker().chunk(doc)
        for c in chunks:
            assert c.metadata is not None
            assert c.metadata.get("source") == "wiki"

    def test_satisfies_chunker_port(self) -> None:
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        assert isinstance(MarkdownChunker(), ChunkerPort)

    def test_package_export(self) -> None:
        from ezrag.adapters.chunking import MarkdownChunker
        from ezrag.core.ports.chunker import ChunkerPort

        assert issubclass(MarkdownChunker, ChunkerPort)

    def test_fallback_subchunks_have_correct_block_type(self) -> None:
        """Subchunks from recursive fallback must inherit block metadata."""
        from ezrag.adapters.chunking.markdown import MarkdownChunker

        big_para = "word " * 300
        content = big_para.strip()
        doc = Document(content=content, id="big3")
        chunker = MarkdownChunker(max_chunk_size=100, chunk_overlap=0)
        chunks = chunker.chunk(doc)
        for c in chunks:
            assert c.metadata is not None
            assert c.metadata.get("block_type") == "paragraph"
