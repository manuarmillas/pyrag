"""Task 1.4 RED: Chunk construction, validation, domain exceptions."""
import pytest
from pyrag.core.models import Document, Chunk
from pyrag.core.errors import PyRAGError, ValidationError
from pyrag.core.validation import validate_document, validate_query, validate_top_k, validate_vector_values


class TestChunkConstruction:
    def test_chunk_requires_kw_only(self) -> None:
        """Chunk must be constructible without positional-arg ordering issues."""
        chunk = Chunk(
            content="hello world",
            id="c1",
            document_id="doc1",
            chunk_index=0,
            start_char=0,
            end_char=11,
        )
        assert chunk.content == "hello world"
        assert chunk.document_id == "doc1"
        assert chunk.chunk_index == 0

    def test_chunk_inherits_document_optional_fields(self) -> None:
        chunk = Chunk(
            content="text",
            id="c2",
            document_id="doc2",
            chunk_index=1,
            start_char=5,
            end_char=9,
        )
        assert chunk.metadata is None

    def test_document_minimal_construction(self) -> None:
        doc = Document(content="hello")
        assert doc.content == "hello"
        assert doc.id is None
        assert doc.metadata is None


class TestValidation:
    def test_validate_document_valid(self) -> None:
        doc = Document(content="some text", id="d1")
        # should not raise
        validate_document(doc)

    def test_validate_document_empty_content_raises(self) -> None:
        doc = Document(content="")
        with pytest.raises(ValidationError, match="content"):
            validate_document(doc)

    def test_validate_query_valid(self) -> None:
        validate_query("what is RAG?")

    def test_validate_query_empty_raises(self) -> None:
        with pytest.raises(ValidationError, match="query"):
            validate_query("")

    def test_validate_top_k_valid(self) -> None:
        validate_top_k(5)

    def test_validate_top_k_zero_raises(self) -> None:
        with pytest.raises(ValidationError, match="top_k"):
            validate_top_k(0)

    def test_validate_top_k_negative_raises(self) -> None:
        with pytest.raises(ValidationError, match="top_k"):
            validate_top_k(-1)

    def test_validate_vector_values_valid(self) -> None:
        validate_vector_values([0.1, 0.2, 0.3])

    def test_validate_vector_values_empty_raises(self) -> None:
        with pytest.raises(ValidationError, match="vector"):
            validate_vector_values([])


class TestErrors:
    def test_validation_error_is_pyrag_error(self) -> None:
        err = ValidationError("bad input")
        assert isinstance(err, PyRAGError)

    def test_error_message_preserved(self) -> None:
        err = ValidationError("top_k must be positive")
        assert "top_k" in str(err)
