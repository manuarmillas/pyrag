"""pyrag.rerankers — public alias namespace for reranker adapters."""
from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["LocalReranker", "CohereReranker", "LLMReranker"]

_LAZY_MAP: dict[str, tuple[str, str]] = {
    "LocalReranker": ("pyrag.adapters.reranking.local", "LocalReranker"),
    "CohereReranker": ("pyrag.adapters.reranking.cohere", "CohereReranker"),
    "LLMReranker": ("pyrag.adapters.reranking.llm", "LLMReranker"),
}

if TYPE_CHECKING:
    from pyrag.adapters.reranking.local import LocalReranker
    from pyrag.adapters.reranking.cohere import CohereReranker
    from pyrag.adapters.reranking.llm import LLMReranker


def __getattr__(name: str) -> object:
    if name in _LAZY_MAP:
        import importlib
        module_path, class_name = _LAZY_MAP[name]
        mod = importlib.import_module(module_path)
        return getattr(mod, class_name)
    raise AttributeError(f"module 'pyrag.rerankers' has no attribute {name!r}")
