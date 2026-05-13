"""pyrag public API."""
from pyrag.facade import RAGClient, rag
from pyrag.core.models import Document, Chunk, Vector, SearchResult, QueryResult, GenerateResult
from pyrag.core.errors import PyRAGError, ValidationError, EmbeddingError, VectorStoreError, PipelineError, GenerationError, MissingDependencyError

__all__ = [
    "RAGClient",
    "rag",
    # Models
    "Document",
    "Chunk",
    "Vector",
    "SearchResult",
    "QueryResult",
    "GenerateResult",
    # Errors
    "PyRAGError",
    "ValidationError",
    "EmbeddingError",
    "VectorStoreError",
    "PipelineError",
    "GenerationError",
    "MissingDependencyError",
]
