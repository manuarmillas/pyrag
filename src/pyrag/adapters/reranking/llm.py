"""LLMReranker: pointwise LLM scoring reranker."""
from __future__ import annotations

import re
from typing import Any

from pyrag.core.models import SearchResult
from pyrag.core.ports.generator import GeneratorPort


class LLMReranker:
    """Scores chunks by asking an injected ``GeneratorPort`` for a relevance float."""

    def __init__(self, generator: GeneratorPort, *, fallback_score: float = 0.0) -> None:
        self._generator = generator
        self._fallback_score = fallback_score

    async def rerank(
        self, query: str, results: list[SearchResult[Any]]
    ) -> list[SearchResult[Any]]:
        scored: list[tuple[float, SearchResult[Any]]] = []
        for result in results:
            prompt = (
                f"Score the relevance of the document to the query from 0.0 to 1.0. "
                f"Return only one number.\n\nQuery:\n{query}\n\nDocument:\n{result.content}"
            )
            try:
                response = await self._generator.generate(prompt, [])
            except Exception:
                score = self._fallback_score
            else:
                match = re.search(r"[-+]?(?:\d*\.\d+|\d+)", response)
                if match:
                    try:
                        score = float(match.group(0))
                    except ValueError:
                        score = self._fallback_score
                else:
                    score = self._fallback_score

            if score < 0.0:
                score = 0.0
            elif score > 1.0:
                score = 1.0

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
