"""Pure validation helpers for pyrag core domain."""
from __future__ import annotations

from pyrag.core.errors import ValidationError
from pyrag.core.models import Document, VectorValues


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
