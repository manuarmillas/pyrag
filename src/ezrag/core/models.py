from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, TypeAlias, TypeVar, Generic

Metadata: TypeAlias = dict[str, Any]
MetadataFilter: TypeAlias = dict[str, Any]
VectorValues: TypeAlias = list[float]

M = TypeVar("M", bound=Mapping[str, Any])


@dataclass(slots=True, kw_only=True)
class Document(Generic[M]):
    content: str
    id: str | None = None
    metadata: M | None = None


@dataclass(slots=True, kw_only=True)
class Chunk(Document[M]):
    id: str  # type: ignore[assignment]
    document_id: str
    chunk_index: int
    start_char: int
    end_char: int


@dataclass(slots=True, kw_only=True)
class Vector(Generic[M]):
    id: str
    values: VectorValues
    content: str
    metadata: M
    document_id: str
    chunk_index: int
    namespace: str | None = None


@dataclass(slots=True, kw_only=True)
class SearchResult(Generic[M]):
    id: str
    score: float
    content: str
    metadata: M
    document_id: str | None = None
    chunk_index: int | None = None
    namespace: str | None = None


@dataclass(slots=True, kw_only=True)
class QueryResult(Generic[M]):
    query: str
    results: list[SearchResult[M]] = field(default_factory=list)
    namespace: str | None = None
    generated_answer: str | None = None


@dataclass(slots=True, kw_only=True)
class GenerateResult(Generic[M]):
    query: str
    answer: str
    sources: list[SearchResult[M]] = field(default_factory=list)
    namespace: str | None = None
