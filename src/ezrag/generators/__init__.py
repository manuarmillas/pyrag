"""ezrag.generators — public alias namespace for generator adapters."""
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
        import importlib
        module_path, class_name = _LAZY_MAP[name]
        mod = importlib.import_module(module_path)
        return getattr(mod, class_name)
    raise AttributeError(f"module 'ezrag.generators' has no attribute {name!r}")
