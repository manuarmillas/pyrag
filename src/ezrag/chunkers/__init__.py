"""ezrag.chunkers — public alias namespace for chunker adapters."""
from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["MarkdownChunker", "PassthroughChunker", "RecursiveChunker", "SemanticChunker"]

_LAZY_MAP: dict[str, tuple[str, str]] = {
    "MarkdownChunker": ("ezrag.adapters.chunking.markdown", "MarkdownChunker"),
    "PassthroughChunker": ("ezrag.adapters.chunking.passthrough", "PassthroughChunker"),
    "RecursiveChunker": ("ezrag.adapters.chunking.recursive", "RecursiveChunker"),
    "SemanticChunker": ("ezrag.adapters.chunking.semantic", "SemanticChunker"),
}

if TYPE_CHECKING:
    from ezrag.adapters.chunking.markdown import MarkdownChunker
    from ezrag.adapters.chunking.passthrough import PassthroughChunker
    from ezrag.adapters.chunking.recursive import RecursiveChunker
    from ezrag.adapters.chunking.semantic import SemanticChunker


def __getattr__(name: str) -> object:
    if name in _LAZY_MAP:
        import importlib
        module_path, class_name = _LAZY_MAP[name]
        mod = importlib.import_module(module_path)
        return getattr(mod, class_name)
    raise AttributeError(f"module 'ezrag.chunkers' has no attribute {name!r}")
