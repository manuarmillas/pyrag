"""OllamaEmbedder: EmbeddingPort adapter using httpx.AsyncClient."""
from __future__ import annotations

from typing import Any, Sequence

from ezrag.core.errors import EmbeddingError, MissingDependencyError

_DEFAULT_BASE_URL = "http://localhost:11434"
_DEFAULT_MODEL = "nomic-embed-text"


class OllamaEmbedder:
    """Implements EmbeddingPort using the Ollama /api/embeddings REST endpoint.

    The ``httpx`` package is imported lazily inside the constructor so that
    the module does not depend on it at import time.  Pass an explicit
    ``client`` to bypass the import entirely (useful for unit tests).
    When a client is provided, ``httpx`` is still imported to enable
    exception handling in request methods; it is cached as ``self._httpx``.
    Injected clients are never closed by this adapter.
    """

    def __init__(
        self,
        *,
        model: str = _DEFAULT_MODEL,
        base_url: str = _DEFAULT_BASE_URL,
        client: Any | None = None,
    ) -> None:
        self._model = model
        self._base_url = base_url
        if client is not None:
            self._client = client
            # Import httpx for exception handling; tolerate absence when client is injected.
            try:
                import httpx as _httpx
                self._httpx = _httpx
            except ImportError:
                self._httpx = None  # type: ignore[assignment]
        else:
            try:
                import httpx as _httpx
            except ImportError as exc:
                raise MissingDependencyError(
                    "httpx is required to use OllamaEmbedder. "
                    "Install it with: pip install 'ezrag[ollama]'"
                ) from exc
            self._httpx = _httpx
            self._client = _httpx.AsyncClient(base_url=base_url)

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
        _httpx = self._httpx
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
        except Exception as exc:
            if _httpx is not None and isinstance(exc, _httpx.RequestError):
                raise EmbeddingError(f"Ollama request failed: {exc}") from exc
            if _httpx is not None and isinstance(exc, _httpx.HTTPStatusError):
                raise EmbeddingError(
                    f"Ollama returned HTTP {exc.response.status_code}: {exc.response.text[:200]}"
                ) from exc
            raise EmbeddingError(f"invalid Ollama response: {exc}") from exc
