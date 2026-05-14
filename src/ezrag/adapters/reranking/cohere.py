"""CohereReranker: Cohere SDK v5+ async reranker."""
from __future__ import annotations

from typing import Any

from ezrag.core.errors import MissingDependencyError
from ezrag.core.models import SearchResult


class CohereReranker:
    """Implements RerankerPort using the Cohere v2 rerank API.

    The ``cohere`` package is imported lazily inside the constructor so that
    the core package does not depend on it at import time.  Pass an explicit
    ``client`` to bypass the import entirely (useful for unit tests).
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "rerank-v3.5",
        client: Any | None = None,
    ) -> None:
        self._model = model

        if client is not None:
            self._client = client
        else:
            try:
                import cohere  # type: ignore[import]
            except ImportError as exc:
                raise MissingDependencyError(
                    "cohere is required to use CohereReranker. "
                    "Install it with: pip install 'ezrag[cohere]'"
                ) from exc
            self._client = cohere.AsyncClientV2(api_key=api_key)

    async def rerank(
        self, query: str, results: list[SearchResult[Any]]
    ) -> list[SearchResult[Any]]:
        if not results:
            return []

        documents = [r.content for r in results]
        response = await self._client.v2.rerank(
            model=self._model,
            query=query,
            documents=documents,
            top_n=len(results),
        )

        index_scores: dict[int, float] = {}
        for item in response.results:
            index_scores[item.index] = item.relevance_score

        scored: list[tuple[float, SearchResult[Any]]] = []
        for idx, result in enumerate(results):
            score = index_scores.get(idx, 0.0)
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
