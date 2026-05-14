"""OpenAIEmbedder: EmbeddingPort adapter using AsyncOpenAI."""
from __future__ import annotations

from typing import Any, Sequence

from ezrag.core.errors import EmbeddingError, MissingDependencyError
from ezrag.core.models import VectorValues


class OpenAIEmbedder:
    """Implements EmbeddingPort using the OpenAI embeddings API.

    The ``openai`` package is imported lazily inside the constructor so that
    the core package does not depend on it at import time.  Pass an explicit
    ``client`` to bypass the import entirely (useful for unit tests).
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "text-embedding-3-small",
        dimensions: int | None = None,
        client: Any | None = None,
        batch_size: int = 2048,
    ) -> None:
        self._model = model
        self._dimensions = dimensions
        self._batch_size = batch_size

        if client is not None:
            self._client = client
        else:
            try:
                from openai import AsyncOpenAI  # type: ignore[import]
            except ImportError as exc:
                raise MissingDependencyError(
                    "openai is required to use OpenAIEmbedder. "
                    "Install it with: pip install 'ezrag[openai]'"
                ) from exc
            self._client = AsyncOpenAI(api_key=api_key)

    async def embed_query(self, text: str) -> VectorValues:
        """Embed a single query text."""
        try:
            kwargs: dict[str, Any] = {"model": self._model, "input": text}
            if self._dimensions is not None:
                kwargs["dimensions"] = self._dimensions
            response = await self._client.embeddings.create(**kwargs)
            return list(response.data[0].embedding)
        except (EmbeddingError, MissingDependencyError):
            raise
        except Exception as exc:
            raise EmbeddingError(str(exc)) from exc

    async def embed_documents(self, texts: Sequence[str]) -> list[VectorValues]:
        """Embed multiple texts, batching at ``batch_size`` texts per call."""
        try:
            results: list[VectorValues] = []
            text_list = list(texts)
            for start in range(0, len(text_list), self._batch_size):
                batch = text_list[start : start + self._batch_size]
                kwargs: dict[str, Any] = {"model": self._model, "input": batch}
                if self._dimensions is not None:
                    kwargs["dimensions"] = self._dimensions
                response = await self._client.embeddings.create(**kwargs)
                results.extend(list(item.embedding) for item in response.data)
            return results
        except (EmbeddingError, MissingDependencyError):
            raise
        except Exception as exc:
            raise EmbeddingError(str(exc)) from exc
