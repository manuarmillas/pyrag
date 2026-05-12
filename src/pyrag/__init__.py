"""pyrag public API."""
from pyrag.facade import RAGClient
from pyrag.core.models import Document, Chunk, Vector, SearchResult, QueryResult
from pyrag.core.errors import PyRAGError, ValidationError, EmbeddingError, VectorStoreError, PipelineError

__all__ = [
    "RAGClient",
    # Models
    "Document",
    "Chunk",
    "Vector",
    "SearchResult",
    "QueryResult",
    # Errors
    "PyRAGError",
    "ValidationError",
    "EmbeddingError",
    "VectorStoreError",
    "PipelineError",
]
