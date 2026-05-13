"""pyrag.adapters.embeddings package — lazy exports to avoid eager optional-dep imports."""
from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["FakeEmbedder", "OllamaEmbedder", "OpenAIEmbedder"]

_LAZY_MAP: dict[str, tuple[str, str]] = {
    "FakeEmbedder": ("pyrag.adapters.embeddings.fake", "FakeEmbedder"),
    "OllamaEmbedder": ("pyrag.adapters.embeddings.ollama", "OllamaEmbedder"),
    "OpenAIEmbedder": ("pyrag.adapters.embeddings.openai", "OpenAIEmbedder"),
}

if TYPE_CHECKING:
    from pyrag.adapters.embeddings.fake import FakeEmbedder
    from pyrag.adapters.embeddings.ollama import OllamaEmbedder
    from pyrag.adapters.embeddings.openai import OpenAIEmbedder


def __getattr__(name: str) -> object:
    if name in _LAZY_MAP:
        module_path, class_name = _LAZY_MAP[name]
        import importlib
        mod = importlib.import_module(module_path)
        return getattr(mod, class_name)
    raise AttributeError(f"module 'pyrag.adapters.embeddings' has no attribute {name!r}")
