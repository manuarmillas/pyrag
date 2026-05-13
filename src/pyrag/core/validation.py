"""Pure validation helpers for pyrag core domain."""
from __future__ import annotations

from pyrag.core.errors import ValidationError
from pyrag.core.models import Chunk, Document, VectorValues


def validate_document(doc: Document) -> None:  # type: ignore[type-arg]
    if not doc.content or not doc.content.strip():
        raise ValidationError("Document content must not be empty.")


def validate_query(text: str) -> None:
    if not text or not text.strip():
        raise ValidationError("query must not be empty.")


def validate_top_k(top_k: int) -> None:
    if top_k <= 0:
        raise ValidationError(f"top_k must be a positive integer, got {top_k}.")


def validate_vector_values(values: VectorValues) -> None:
    if not values:
        raise ValidationError("vector values must not be empty.")


def validate_chunk(chunk: Chunk) -> None:  # type: ignore[type-arg]
    if not chunk.document_id:
        raise ValidationError("document_id must not be empty.")
    if chunk.chunk_index < 0:
        raise ValidationError(f"chunk_index must be >= 0, got {chunk.chunk_index}.")
    if chunk.end_char <= chunk.start_char:
        raise ValidationError(
            f"end_char ({chunk.end_char}) must be greater than start_char ({chunk.start_char})."
        )


def validate_chunker_config(max_chunk_size: int, chunk_overlap: int) -> None:
    if max_chunk_size <= 0:
        raise ValidationError(f"max_chunk_size must be > 0, got {max_chunk_size}.")
    if chunk_overlap < 0:
        raise ValidationError(f"chunk_overlap must be >= 0, got {chunk_overlap}.")
    if chunk_overlap >= max_chunk_size:
        raise ValidationError(
            f"chunk_overlap ({chunk_overlap}) must be < max_chunk_size ({max_chunk_size})."
        )


def validate_semantic_chunker_config(
    max_chunk_size: int,
    chunk_overlap: int,
    similarity_threshold: float,
    min_token_overlap: int,
) -> None:
    validate_chunker_config(max_chunk_size=max_chunk_size, chunk_overlap=chunk_overlap)
    if not (0.0 <= similarity_threshold <= 1.0):
        raise ValidationError(
            f"similarity_threshold must be between 0.0 and 1.0, got {similarity_threshold}."
        )
    if min_token_overlap < 0:
        raise ValidationError(
            f"min_token_overlap must be >= 0, got {min_token_overlap}."
        )
