"""ChunkerPort protocol definition."""
from __future__ import annotations

from typing import Any, Protocol, Sequence, runtime_checkable

from pyrag.core.models import Chunk, Document


@runtime_checkable
class ChunkerPort(Protocol):
    def chunk(self, document: Document[Any]) -> Sequence[Chunk[Any]]: ...
