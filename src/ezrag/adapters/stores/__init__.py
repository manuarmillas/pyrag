"""ezrag.adapters.stores package — lazy exports to avoid eager optional-dep imports."""
from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["InMemoryVectorStore", "FirestoreVectorStore", "PgVectorStore"]

_LAZY_MAP: dict[str, tuple[str, str]] = {
    "InMemoryVectorStore": ("ezrag.adapters.stores.memory", "InMemoryVectorStore"),
    "FirestoreVectorStore": ("ezrag.adapters.stores.firestore", "FirestoreVectorStore"),
    "PgVectorStore": ("ezrag.adapters.stores.pgvector", "PgVectorStore"),
}

if TYPE_CHECKING:
    from ezrag.adapters.stores.memory import InMemoryVectorStore
    from ezrag.adapters.stores.firestore import FirestoreVectorStore
    from ezrag.adapters.stores.pgvector import PgVectorStore


def __getattr__(name: str) -> object:
    if name in _LAZY_MAP:
        module_path, class_name = _LAZY_MAP[name]
        import importlib
        mod = importlib.import_module(module_path)
        return getattr(mod, class_name)
    raise AttributeError(f"module 'ezrag.adapters.stores' has no attribute {name!r}")
