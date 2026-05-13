"""Domain exceptions for pyrag SDK."""


class PyRAGError(Exception):
    """Base exception for all pyrag domain errors."""


class ValidationError(PyRAGError):
    """Raised when input validation fails."""


class EmbeddingError(PyRAGError):
    """Raised when an embedding operation fails."""


class VectorStoreError(PyRAGError):
    """Raised when a vector store operation fails."""


class PipelineError(PyRAGError):
    """Raised when a pipeline orchestration step fails."""


class MissingDependencyError(PyRAGError, ImportError):
    """Raised when an optional dependency is not installed."""


class GenerationError(PyRAGError):
    """Raised when a generation operation fails."""
