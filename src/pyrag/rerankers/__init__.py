"""pyrag.rerankers — public namespace for reranker adapters.

This module is a future extension point. No concrete reranker adapters are
currently provided. Downstream code may safely ``import pyrag.rerankers``
without raising an ImportError, and may check ``__all__`` to discover
available names.
"""
from __future__ import annotations

__all__: list[str] = []


def __getattr__(name: str) -> object:
    raise AttributeError(f"module 'pyrag.rerankers' has no attribute {name!r}")
