"""ezrag public API."""
from ezrag.facade import RAGClient, rag
from ezrag.core.models import Document, Chunk, Vector, SearchResult, QueryResult, GenerateResult
from ezrag.core.errors import EzRAGError, ValidationError, EmbeddingError, VectorStoreError, PipelineError, GenerationError, MissingDependencyError
from ezrag.core.ports.events import RagEvent, EventContext, EventEmitter, EventSink, NoopEventSink, SafeEventSink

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
    # Event types
    "RagEvent",
    "EventContext",
    "EventEmitter",
    "EventSink",
    "NoopEventSink",
    "SafeEventSink",
]
