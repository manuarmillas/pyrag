"""OllamaEmbedder: EmbeddingPort adapter using httpx.AsyncClient."""
from __future__ import annotations

from typing import Sequence

import httpx

from pyrag.core.errors import EmbeddingError

_DEFAULT_BASE_URL = "http://localhost:11434"
_DEFAULT_MODEL = "nomic-embed-text"


class OllamaEmbedder:
    """Implements EmbeddingPort using the Ollama /api/embeddings REST endpoint.

    Pass an explicit ``client`` to control lifecycle (e.g. in tests).
    When ``client`` is None, an internal client is created with ``base_url``.
    Injected clients are never closed by this adapter.
    """

    def __init__(
        self,
        *,
        model: str = _DEFAULT_MODEL,
        base_url: str = _DEFAULT_BASE_URL,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._model = model
        self._base_url = base_url
        self._client = client if client is not None else httpx.AsyncClient(base_url=base_url)

    async def embed_query(self, text: str) -> list[float]:
        """Embed a single query text via /api/embeddings."""
        return await self._request_embedding(text)

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed multiple texts sequentially, one request per text."""
        results: list[list[float]] = []
        for text in texts:
            embedding = await self._request_embedding(text)
            results.append(embedding)
        return results

    async def _request_embedding(self, text: str) -> list[float]:
        try:
            response = await self._client.post(
                "/api/embeddings",
                json={"model": self._model, "prompt": text},
            )
            response.raise_for_status()
            data = response.json()
            raw = data.get("embedding")
            if not isinstance(raw, list):
                raise EmbeddingError("invalid Ollama response: missing or invalid 'embedding' key")
            return [float(v) for v in raw]
        except EmbeddingError:
            raise
        except httpx.RequestError as exc:
            raise EmbeddingError(f"Ollama request failed: {exc}") from exc
        except httpx.HTTPStatusError as exc:
            raise EmbeddingError(
                f"Ollama returned HTTP {exc.response.status_code}: {exc.response.text[:200]}"
            ) from exc
        except Exception as exc:
            raise EmbeddingError(f"invalid Ollama response: {exc}") from exc
