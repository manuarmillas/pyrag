"""LocalEmbedder / FakeEmbedder: deterministic hash-based local adapter implementing EmbeddingPort."""
from __future__ import annotations

import hashlib
import struct
from typing import Sequence

from pyrag.core.models import VectorValues

_DIMENSIONS = 64


def _text_to_vector(text: str) -> VectorValues:
    """Deterministic vector from text via repeated SHA-256 hashing."""
    result: list[float] = []
    seed = text.encode()
    while len(result) < _DIMENSIONS:
        digest = hashlib.sha256(seed).digest()
        # unpack 8 floats (32 bytes) from each digest
        floats = struct.unpack("8f", digest[:32])
        result.extend(floats)
        seed = digest
    return result[:_DIMENSIONS]


class FakeEmbedder:
    """Adapter that returns deterministic fake embeddings without network calls."""

    async def embed_documents(self, texts: Sequence[str]) -> list[VectorValues]:
        return [_text_to_vector(t) for t in texts]

    async def embed_query(self, text: str) -> VectorValues:
        return _text_to_vector(text)


#: Canonical public name for the local deterministic embedder.
#: ``FakeEmbedder`` is preserved as a backward-compatible alias.
LocalEmbedder = FakeEmbedder
