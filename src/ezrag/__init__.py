"""ezrag public API."""
from ezrag.facade import RAGClient, rag
from ezrag.core.models import Document, Chunk, Vector, SearchResult, QueryResult, GenerateResult
from ezrag.core.errors import EzRAGError, ValidationError, EmbeddingError, VectorStoreError, PipelineError, GenerationError, MissingDependencyError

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
    "EzRAGError",
    "ValidationError",
    "EmbeddingError",
    "VectorStoreError",
    "PipelineError",
    "GenerationError",
    "MissingDependencyError",
]
