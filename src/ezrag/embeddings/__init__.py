"""ezrag.embeddings — public alias namespace for embedding adapters."""
from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["FakeEmbedder", "LocalEmbedder", "OllamaEmbedder", "OpenAIEmbedder"]

_LAZY_MAP: dict[str, tuple[str, str]] = {
    "FakeEmbedder": ("ezrag.adapters.embeddings.fake", "FakeEmbedder"),
    "LocalEmbedder": ("ezrag.adapters.embeddings.fake", "LocalEmbedder"),
    "OllamaEmbedder": ("ezrag.adapters.embeddings.ollama", "OllamaEmbedder"),
    "OpenAIEmbedder": ("ezrag.adapters.embeddings.openai", "OpenAIEmbedder"),
}

if TYPE_CHECKING:
    from ezrag.adapters.embeddings.fake import FakeEmbedder, LocalEmbedder
    from ezrag.adapters.embeddings.ollama import OllamaEmbedder
    from ezrag.adapters.embeddings.openai import OpenAIEmbedder


def __getattr__(name: str) -> object:
    if name in _LAZY_MAP:
        import importlib
        module_path, class_name = _LAZY_MAP[name]
        mod = importlib.import_module(module_path)
        return getattr(mod, class_name)
    raise AttributeError(f"module 'ezrag.embeddings' has no attribute {name!r}")
