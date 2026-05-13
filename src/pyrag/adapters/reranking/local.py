"""LocalReranker: zero-dependency keyword-overlap reranker."""
from __future__ import annotations

import re
from typing import Any

from pyrag.core.models import SearchResult


class LocalReranker:
    """Scores chunks via token-set Jaccard overlap between query and document content."""

    async def rerank(
        self, query: str, results: list[SearchResult[Any]]
    ) -> list[SearchResult[Any]]:
        query_terms = set(re.findall(r"\w+", query.lower()))
        scored: list[tuple[float, SearchResult[Any]]] = []
        for result in results:
            doc_terms = set(re.findall(r"\w+", result.content.lower()))
            if not query_terms or not doc_terms:
                score = 0.0
            else:
                intersection = query_terms & doc_terms
                union = query_terms | doc_terms
                score = len(intersection) / len(union)
            scored.append((score, result))

        scored.sort(key=lambda x: x[0], reverse=True)

        return [
            SearchResult(
                id=r.id,
                score=score,
                content=r.content,
                metadata=r.metadata,
                document_id=r.document_id,
                chunk_index=r.chunk_index,
                namespace=r.namespace,
            )
            for score, r in scored
        ]
