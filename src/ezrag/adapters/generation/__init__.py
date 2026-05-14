"""ezrag.adapters.generation package — lazy exports to avoid eager optional-dep imports."""
from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["OllamaGenerator", "OpenAIGenerator"]

_LAZY_MAP: dict[str, tuple[str, str]] = {
    "OllamaGenerator": ("ezrag.adapters.generation.ollama", "OllamaGenerator"),
    "OpenAIGenerator": ("ezrag.adapters.generation.openai", "OpenAIGenerator"),
}

if TYPE_CHECKING:
    from ezrag.adapters.generation.ollama import OllamaGenerator
    from ezrag.adapters.generation.openai import OpenAIGenerator


def __getattr__(name: str) -> object:
    if name in _LAZY_MAP:
        module_path, class_name = _LAZY_MAP[name]
        import importlib
        mod = importlib.import_module(module_path)
        return getattr(mod, class_name)
    raise AttributeError(f"module 'ezrag.adapters.generation' has no attribute {name!r}")
