"""MarkdownChunker: structure-aware Markdown splitting adapter."""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import Any, Sequence

from pyrag.core.models import Chunk, Document
from pyrag.core.validation import validate_chunker_config
from pyrag.adapters.chunking.recursive import RecursiveChunker

# ATX heading pattern: 1-6 `#` followed by at least one space then content.
_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
# Fenced code fence opening line: 3+ backticks or tildes, optional info string.
_FENCE_OPEN_RE = re.compile(r"^(`{3,}|~{3,})(.*)")


@dataclass
class _Block:
    content: str
    start_char: int
    end_char: int
    block_type: str  # "heading" | "paragraph" | "code"
    # heading-specific
    heading_level: int | None = None
    heading_text: str | None = None
    # code-specific
    language: str | None = None


def _parse_blocks(text: str) -> list[_Block]:  # noqa: C901
    """Parse *text* into Markdown blocks with absolute character offsets.

    Uses a line-by-line state machine with states NORMAL, IN_PARAGRAPH,
    and IN_CODE to emit heading, paragraph, and fenced-code blocks.
    """
    blocks: list[_Block] = []
    lines = text.splitlines(keepends=True)
    cursor = 0

    NORMAL = "normal"
    IN_PARAGRAPH = "paragraph"
    IN_CODE = "code"

    state = NORMAL
    buf_start = 0
    buf_lines: list[str] = []
    pending_lang: str | None = None
    fence_char: str | None = None

    def flush_paragraph() -> None:
        nonlocal state, buf_lines
        content = "".join(buf_lines).rstrip("\n")
        if content.strip():
            blocks.append(_Block(
                content=content,
                start_char=buf_start,
                end_char=buf_start + len(content),
                block_type="paragraph",
            ))
        buf_lines = []
        state = NORMAL

    for line in lines:
        line_len = len(line)
        stripped = line.rstrip("\n")
        is_blank = not stripped.strip()

        if state == IN_CODE:
            buf_lines.append(line)
            close_stripped = stripped.strip()
            if (
                fence_char is not None
                and close_stripped
                and all(c == fence_char for c in close_stripped)
                and len(close_stripped) >= 3
            ):
                raw = "".join(buf_lines)
                content = raw.rstrip("\n")
                blocks.append(_Block(
                    content=content,
                    start_char=buf_start,
                    end_char=buf_start + len(content),
                    block_type="code",
                    language=pending_lang,
                ))
                buf_lines = []
                state = NORMAL
                pending_lang = None
                fence_char = None
            cursor += line_len
            continue

        if is_blank:
            if state == IN_PARAGRAPH:
                flush_paragraph()
            cursor += line_len
            continue

        # ATX heading?
        m = _ATX_HEADING_RE.match(stripped)
        if m:
            if state == IN_PARAGRAPH:
                flush_paragraph()
            hashes, htxt = m.group(1), m.group(2).strip()
            content = stripped
            blocks.append(_Block(
                content=content,
                start_char=cursor,
                end_char=cursor + len(content),
                block_type="heading",
                heading_level=len(hashes),
                heading_text=htxt,
            ))
            cursor += line_len
            continue

        # Fenced code open?
        fm = _FENCE_OPEN_RE.match(stripped)
        if fm:
            if state == IN_PARAGRAPH:
                flush_paragraph()
            opener = fm.group(1)
            lang_info = fm.group(2).strip()
            fence_char = opener[0]
            pending_lang = lang_info if lang_info else None
            state = IN_CODE
            buf_start = cursor
            buf_lines = [line]
            cursor += line_len
            continue

        # Regular line → paragraph
        if state == IN_PARAGRAPH:
            buf_lines.append(line)
        else:
            state = IN_PARAGRAPH
            buf_start = cursor
            buf_lines = [line]
        cursor += line_len

    # EOF flush
    if state == IN_PARAGRAPH and buf_lines:
        flush_paragraph()
    elif state == IN_CODE and buf_lines:
        raw = "".join(buf_lines)
        content = raw.rstrip("\n")
        if content.strip():
            blocks.append(_Block(
                content=content,
                start_char=buf_start,
                end_char=buf_start + len(content),
                block_type="code",
                language=pending_lang,
            ))

    return blocks


class MarkdownChunker:
    """Splits a document at Markdown structural boundaries (headings, paragraphs, code blocks).

    Blocks exceeding *max_chunk_size* are further split by a composed
    :class:`RecursiveChunker` with offsets rebased into the original document.
    """

    def __init__(self, max_chunk_size: int = 1000, chunk_overlap: int = 0) -> None:
        validate_chunker_config(max_chunk_size=max_chunk_size, chunk_overlap=chunk_overlap)
        self._max_chunk_size = max_chunk_size
        self._chunk_overlap = chunk_overlap
        self._fallback = RecursiveChunker(
            max_chunk_size=max_chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def chunk(self, document: Document[Any]) -> Sequence[Chunk[Any]]:
        document_id = document.id or str(uuid.uuid4())
        content = document.content
        base_meta: dict[str, Any] = dict(document.metadata) if document.metadata is not None else {}

        if not content:
            return []

        blocks = _parse_blocks(content)
        result: list[Chunk[Any]] = []
        chunk_index = 0

        for block in blocks:
            block_meta: dict[str, Any] = dict(base_meta)
            block_meta["block_type"] = block.block_type
            if block.block_type == "heading":
                block_meta["heading_level"] = block.heading_level
                block_meta["heading_text"] = block.heading_text
            if block.block_type == "code" and block.language is not None:
                block_meta["language"] = block.language

            if len(block.content) <= self._max_chunk_size:
                result.append(Chunk(
                    content=block.content,
                    id=f"{document_id}:chunk:{chunk_index}",
                    document_id=document_id,
                    chunk_index=chunk_index,
                    start_char=block.start_char,
                    end_char=block.end_char,
                    metadata=block_meta,  # type: ignore[arg-type]
                ))
                chunk_index += 1
            else:
                # Fallback: delegate to RecursiveChunker then rebase offsets.
                sub_doc: Document[Any] = Document(
                    content=block.content,
                    id=document_id,
                    metadata=block_meta,
                )
                subchunks = self._fallback.chunk(sub_doc)
                for sub in subchunks:
                    result.append(Chunk(
                        content=sub.content,
                        id=f"{document_id}:chunk:{chunk_index}",
                        document_id=document_id,
                        chunk_index=chunk_index,
                        start_char=block.start_char + sub.start_char,
                        end_char=block.start_char + sub.end_char,
                        metadata=dict(block_meta),  # type: ignore[arg-type]
                    ))
                    chunk_index += 1

        return result
