"""SemanticChunker: lexical-heuristic sentence-grouping adapter.

This is a deterministic, zero-dependency chunker. It uses regex sentence
segmentation and Jaccard similarity over lowercased word-token sets to
group adjacent sentences. It does NOT use embeddings or any ML model.

Oversized sentences/groups are delegated to RecursiveChunker with rebased
character offsets, matching the MarkdownChunker fallback pattern.
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import Any, Sequence

from ezrag.core.models import Chunk, Document
from ezrag.core.validation import validate_semantic_chunker_config
from ezrag.adapters.chunking.recursive import RecursiveChunker

# Sentence-ending punctuation followed by whitespace or end of string.
# Handles common abbreviations to avoid false splits.
_ABBREV_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|vs|etc|e\.g|i\.e|St|Ave|Blvd|Inc|Ltd|Corp|Co)\."
    r"(?=\s|$)",
    re.IGNORECASE,
)
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"])")
_TOKEN_RE = re.compile(r"\b\w+\b")


@dataclass
class _Span:
    text: str
    start: int
    end: int


def _split_sentences(text: str) -> list[_Span]:
    """Split *text* into sentence spans with original character offsets.

    Uses a regex-based approach that avoids splitting on common abbreviations.
    Returns spans where ``text[span.start:span.end] == span.text``.
    """
    # Replace abbreviation periods with a placeholder to avoid false splits
    placeholder = "\x00"
    protected = _ABBREV_RE.sub(lambda m: m.group(0).replace(".", placeholder), text)

    # Find split points in protected text
    splits = [0]
    for m in _SENTENCE_END_RE.finditer(protected):
        splits.append(m.end())
    splits.append(len(text))

    spans: list[_Span] = []
    for i in range(len(splits) - 1):
        raw = text[splits[i]:splits[i + 1]]
        stripped = raw.strip()
        if not stripped:
            continue
        # Find the actual start of the stripped content in the original text
        offset = raw.index(stripped[0]) if stripped else 0
        start = splits[i] + offset
        end = start + len(stripped)
        spans.append(_Span(text=stripped, start=start, end=end))

    return spans


def _tokenize(text: str) -> set[str]:
    """Return lowercased word tokens from *text*."""
    return set(_TOKEN_RE.findall(text.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard similarity between two token sets."""
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


class SemanticChunker:
    """Splits a document into semantically coherent chunks using lexical similarity.

    Groups adjacent sentences by deterministic Jaccard similarity over
    lowercased word-token sets. Sentences or groups exceeding *max_chunk_size*
    are further split by a composed :class:`RecursiveChunker`.

    This is a heuristic lexical approach — NOT embedding-based.
    """

    def __init__(
        self,
        max_chunk_size: int = 1000,
        chunk_overlap: int = 0,
        similarity_threshold: float = 0.5,
        min_token_overlap: int = 1,
    ) -> None:
        validate_semantic_chunker_config(
            max_chunk_size=max_chunk_size,
            chunk_overlap=chunk_overlap,
            similarity_threshold=similarity_threshold,
            min_token_overlap=min_token_overlap,
        )
        self._max_chunk_size = max_chunk_size
        self._chunk_overlap = chunk_overlap
        self._similarity_threshold = similarity_threshold
        self._min_token_overlap = min_token_overlap
        self._fallback = RecursiveChunker(
            max_chunk_size=max_chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def chunk(self, document: Document[Any]) -> Sequence[Chunk[Any]]:
        document_id = document.id or str(uuid.uuid4())
        content = document.content
        base_meta: dict[str, Any] = (
            dict(document.metadata) if document.metadata is not None else {}
        )

        if not content or not content.strip():
            return []

        sentences = _split_sentences(content)
        if not sentences:
            return []

        groups = self._group_sentences(sentences)
        result: list[Chunk[Any]] = []
        chunk_index = 0

        for group_spans in groups:
            group_text = content[group_spans[0].start:group_spans[-1].end]
            group_start = group_spans[0].start
            group_end = group_spans[-1].end
            sentence_count = len(group_spans)

            chunk_meta: dict[str, Any] = dict(base_meta)
            chunk_meta["chunk_type"] = "semantic"
            chunk_meta["sentence_count"] = sentence_count
            chunk_meta["similarity_threshold"] = self._similarity_threshold

            if len(group_text) <= self._max_chunk_size:
                result.append(
                    Chunk(
                        content=group_text,
                        id=f"{document_id}:chunk:{chunk_index}",
                        document_id=document_id,
                        chunk_index=chunk_index,
                        start_char=group_start,
                        end_char=group_end,
                        metadata=chunk_meta,  # type: ignore[arg-type]
                    )
                )
                chunk_index += 1
            else:
                # Fallback: delegate oversized group to RecursiveChunker
                sub_doc: Document[Any] = Document(
                    content=group_text,
                    id=document_id,
                    metadata=chunk_meta,
                )
                subchunks = self._fallback.chunk(sub_doc)
                for sub in subchunks:
                    result.append(
                        Chunk(
                            content=sub.content,
                            id=f"{document_id}:chunk:{chunk_index}",
                            document_id=document_id,
                            chunk_index=chunk_index,
                            start_char=group_start + sub.start_char,
                            end_char=group_start + sub.end_char,
                            metadata=dict(chunk_meta),  # type: ignore[arg-type]
                        )
                    )
                    chunk_index += 1

        return result

    def _group_sentences(self, sentences: list[_Span]) -> list[list[_Span]]:
        """Group adjacent sentences by lexical similarity.

        A sentence joins the current group when:
        - the combined text would stay within *max_chunk_size*, AND
        - either Jaccard(group_tokens, sentence_tokens) >= similarity_threshold
          OR intersection size >= min_token_overlap.
        """
        if not sentences:
            return []

        groups: list[list[_Span]] = []
        current_group: list[_Span] = [sentences[0]]
        current_tokens = _tokenize(sentences[0].text)
        current_len = len(sentences[0].text)

        for span in sentences[1:]:
            span_tokens = _tokenize(span.text)
            candidate_len = current_len + 1 + len(span.text)  # +1 for space

            similar = (
                _jaccard(current_tokens, span_tokens) >= self._similarity_threshold
                or (
                    self._min_token_overlap > 0
                    and len(current_tokens & span_tokens) >= self._min_token_overlap
                )
            )

            if similar and candidate_len <= self._max_chunk_size:
                current_group.append(span)
                current_tokens |= span_tokens
                current_len = candidate_len
            else:
                groups.append(current_group)
                current_group = [span]
                current_tokens = span_tokens
                current_len = len(span.text)

        groups.append(current_group)
        return groups
