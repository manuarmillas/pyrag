"""PassthroughChunker: single-chunk adapter that preserves backward compatibility."""
from __future__ import annotations

import uuid
from typing import Any, Sequence

from pyrag.core.models import Chunk, Document


class PassthroughChunker:
    """Returns the entire document as a single chunk."""

    def chunk(self, document: Document[Any]) -> Sequence[Chunk[Any]]:
        document_id = document.id or str(uuid.uuid4())
        chunk_id = f"{document_id}:chunk:0"
        content = document.content
        metadata = dict(document.metadata) if document.metadata is not None else {}
        return [
            Chunk(
                content=content,
                id=chunk_id,
                document_id=document_id,
                chunk_index=0,
                start_char=0,
                end_char=len(content),
                metadata=metadata,  # type: ignore[arg-type]
            )
        ]
