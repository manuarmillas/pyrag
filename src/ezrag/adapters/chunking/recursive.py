"""RecursiveChunker: size-based text splitting adapter."""
from __future__ import annotations

import uuid
from typing import Any, Sequence

from ezrag.core.models import Chunk, Document
from ezrag.core.validation import validate_chunker_config

_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


class RecursiveChunker:
    """Splits document text into size-limited chunks with optional overlap."""

    def __init__(self, max_chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        validate_chunker_config(max_chunk_size=max_chunk_size, chunk_overlap=chunk_overlap)
        self._max_chunk_size = max_chunk_size
        self._chunk_overlap = chunk_overlap

    def chunk(self, document: Document[Any]) -> Sequence[Chunk[Any]]:
        document_id = document.id or str(uuid.uuid4())
        content = document.content
        metadata = dict(document.metadata) if document.metadata is not None else {}

        if not content:
            return []

        segments = self._split(content)
        chunks: list[Chunk[Any]] = []
        chunk_index = 0
        pos = 0

        for segment in segments:
            start = content.find(segment, pos)
            if start == -1:
                start = pos
            end = start + len(segment)

            chunks.append(
                Chunk(
                    content=segment,
                    id=f"{document_id}:chunk:{chunk_index}",
                    document_id=document_id,
                    chunk_index=chunk_index,
                    start_char=start,
                    end_char=end,
                    metadata=dict(metadata),  # type: ignore[arg-type]
                )
            )
            chunk_index += 1
            pos = max(0, end - self._chunk_overlap)

        return chunks

    def _split(self, text: str) -> list[str]:
        """Recursively split text using separators, hard-slicing oversize segments."""
        for sep in _SEPARATORS:
            if sep == "":
                # hard-slice fallback
                segments: list[str] = []
                i = 0
                while i < len(text):
                    segments.append(text[i : i + self._max_chunk_size])
                    i += self._max_chunk_size - self._chunk_overlap
                return [s for s in segments if s]
            parts = text.split(sep) if sep else [text]
            if len(parts) <= 1:
                continue
            # merge small parts back up to max_chunk_size
            result: list[str] = []
            current = ""
            for part in parts:
                candidate = (current + sep + part).strip() if current else part.strip()
                if len(candidate) <= self._max_chunk_size:
                    current = candidate
                else:
                    if current:
                        result.append(current)
                    # if part itself is too large, recurse
                    if len(part.strip()) > self._max_chunk_size:
                        result.extend(self._split(part.strip()))
                        current = ""
                    else:
                        current = part.strip()
            if current:
                result.append(current)
            if result:
                return [s for s in result if s]
        return [text]
