"""Domain exceptions for ezrag SDK."""


class EzRAGError(Exception):
    """Base exception for all ezrag domain errors."""


class ValidationError(EzRAGError):
    """Raised when input validation fails."""


class EmbeddingError(EzRAGError):
    """Raised when an embedding operation fails."""


class VectorStoreError(EzRAGError):
    """Raised when a vector store operation fails."""


class PipelineError(EzRAGError):
    """Raised when a pipeline orchestration step fails."""


class MissingDependencyError(EzRAGError, ImportError):
    """Raised when an optional dependency is not installed."""


class GenerationError(EzRAGError):
    """Raised when a generation operation fails."""
