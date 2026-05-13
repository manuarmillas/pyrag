"""Task 1.4 RED: Chunk construction, validation, domain exceptions."""
import pytest
from pyrag.core.models import Document, Chunk
from pyrag.core.errors import PyRAGError, ValidationError
from pyrag.core.validation import validate_document, validate_query, validate_top_k, validate_vector_values, validate_chunk, validate_chunker_config, validate_semantic_chunker_config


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


class TestValidateChunk:
    def test_valid_chunk_passes(self) -> None:
        chunk = Chunk(
            content="hello world",
            id="c1",
            document_id="doc1",
            chunk_index=0,
            start_char=0,
            end_char=11,
        )
        validate_chunk(chunk)  # must not raise

    def test_chunk_negative_chunk_index_raises(self) -> None:
        chunk = Chunk(
            content="text",
            id="c1",
            document_id="doc1",
            chunk_index=-1,
            start_char=0,
            end_char=4,
        )
        with pytest.raises(ValidationError, match="chunk_index"):
            validate_chunk(chunk)

    def test_chunk_end_not_greater_than_start_raises(self) -> None:
        chunk = Chunk(
            content="text",
            id="c1",
            document_id="doc1",
            chunk_index=0,
            start_char=5,
            end_char=3,
        )
        with pytest.raises(ValidationError, match="end_char"):
            validate_chunk(chunk)

    def test_chunk_missing_document_id_raises(self) -> None:
        chunk = Chunk(
            content="text",
            id="c1",
            document_id="",
            chunk_index=0,
            start_char=0,
            end_char=4,
        )
        with pytest.raises(ValidationError, match="document_id"):
            validate_chunk(chunk)


class TestValidateChunkerConfig:
    def test_valid_config_passes(self) -> None:
        validate_chunker_config(max_chunk_size=500, chunk_overlap=100)  # must not raise

    def test_zero_max_chunk_size_raises(self) -> None:
        with pytest.raises(ValidationError, match="max_chunk_size"):
            validate_chunker_config(max_chunk_size=0, chunk_overlap=0)

    def test_negative_max_chunk_size_raises(self) -> None:
        with pytest.raises(ValidationError, match="max_chunk_size"):
            validate_chunker_config(max_chunk_size=-10, chunk_overlap=0)

    def test_overlap_equal_to_max_size_raises(self) -> None:
        with pytest.raises(ValidationError, match="chunk_overlap"):
            validate_chunker_config(max_chunk_size=100, chunk_overlap=100)

    def test_overlap_greater_than_max_size_raises(self) -> None:
        with pytest.raises(ValidationError, match="chunk_overlap"):
            validate_chunker_config(max_chunk_size=100, chunk_overlap=200)

    def test_negative_overlap_raises(self) -> None:
        with pytest.raises(ValidationError, match="chunk_overlap"):
            validate_chunker_config(max_chunk_size=100, chunk_overlap=-1)


class TestValidateSemanticChunkerConfig:
    def test_valid_config_passes(self) -> None:
        validate_semantic_chunker_config(
            max_chunk_size=500, chunk_overlap=0, similarity_threshold=0.5, min_token_overlap=1
        )

    def test_zero_max_chunk_size_raises(self) -> None:
        with pytest.raises(ValidationError, match="max_chunk_size"):
            validate_semantic_chunker_config(
                max_chunk_size=0, chunk_overlap=0, similarity_threshold=0.5, min_token_overlap=0
            )

    def test_negative_max_chunk_size_raises(self) -> None:
        with pytest.raises(ValidationError, match="max_chunk_size"):
            validate_semantic_chunker_config(
                max_chunk_size=-5, chunk_overlap=0, similarity_threshold=0.5, min_token_overlap=0
            )

    def test_overlap_equal_to_max_size_raises(self) -> None:
        with pytest.raises(ValidationError, match="chunk_overlap"):
            validate_semantic_chunker_config(
                max_chunk_size=100, chunk_overlap=100, similarity_threshold=0.5, min_token_overlap=0
            )

    def test_negative_overlap_raises(self) -> None:
        with pytest.raises(ValidationError, match="chunk_overlap"):
            validate_semantic_chunker_config(
                max_chunk_size=100, chunk_overlap=-1, similarity_threshold=0.5, min_token_overlap=0
            )

    def test_similarity_threshold_above_one_raises(self) -> None:
        with pytest.raises(ValidationError, match="similarity_threshold"):
            validate_semantic_chunker_config(
                max_chunk_size=100, chunk_overlap=0, similarity_threshold=1.1, min_token_overlap=0
            )

    def test_similarity_threshold_below_zero_raises(self) -> None:
        with pytest.raises(ValidationError, match="similarity_threshold"):
            validate_semantic_chunker_config(
                max_chunk_size=100, chunk_overlap=0, similarity_threshold=-0.1, min_token_overlap=0
            )

    def test_negative_min_token_overlap_raises(self) -> None:
        with pytest.raises(ValidationError, match="min_token_overlap"):
            validate_semantic_chunker_config(
                max_chunk_size=100, chunk_overlap=0, similarity_threshold=0.5, min_token_overlap=-1
            )

    def test_boundary_similarity_threshold_zero_and_one_passes(self) -> None:
        validate_semantic_chunker_config(
            max_chunk_size=100, chunk_overlap=0, similarity_threshold=0.0, min_token_overlap=0
        )
        validate_semantic_chunker_config(
            max_chunk_size=100, chunk_overlap=0, similarity_threshold=1.0, min_token_overlap=0
        )


class TestGenerateResult:
    def test_generate_result_required_fields(self) -> None:
        from pyrag.core.models import GenerateResult

        result = GenerateResult(
            query="what is RAG?",
            answer="RAG is retrieval-augmented generation.",
        )
        assert result.query == "what is RAG?"
        assert result.answer == "RAG is retrieval-augmented generation."
        assert result.sources == []
        assert result.namespace is None

    def test_generate_result_with_sources_and_namespace(self) -> None:
        from pyrag.core.models import GenerateResult, SearchResult

        sr: SearchResult[dict] = SearchResult(
            id="c1", score=0.9, content="Some content.", metadata={}, document_id="d1"
        )
        result = GenerateResult(
            query="query",
            answer="answer",
            sources=[sr],
            namespace="ns-test",
        )
        assert len(result.sources) == 1
        assert result.sources[0].id == "c1"
        assert result.namespace == "ns-test"


class TestGenerationError:
    def test_generation_error_is_pyrag_error(self) -> None:
        from pyrag.core.errors import GenerationError

        err = GenerationError("generator failed")
        assert isinstance(err, PyRAGError)

    def test_generation_error_exported_from_package(self) -> None:
        from pyrag import GenerationError  # type: ignore[attr-defined]

        err = GenerationError("adapter error")
        assert str(err) == "adapter error"

    def test_generate_result_exported_from_package(self) -> None:
        from pyrag import GenerateResult  # type: ignore[attr-defined]

        result = GenerateResult(query="q", answer="a")
        assert result.query == "q"
