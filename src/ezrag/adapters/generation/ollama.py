"""OllamaGenerator: GeneratorPort adapter using httpx.AsyncClient."""
from __future__ import annotations

from typing import Any

from ezrag.core.errors import MissingDependencyError, PipelineError

_DEFAULT_BASE_URL = "http://localhost:11434"
_DEFAULT_MODEL = "llama3.2"
_DEFAULT_SYSTEM_PROMPT = "You are a helpful RAG assistant."


class OllamaGenerator:
    """Implements GeneratorPort using the Ollama /api/generate REST endpoint.

    The ``httpx`` package is imported lazily inside the constructor so that
    the module does not depend on it at import time.  Pass an explicit
    ``client`` to bypass the import entirely (useful for unit tests).
    When a client is provided, ``httpx`` is still imported to enable
    exception handling in request methods; it is cached as ``self._httpx``.
    Injected clients are never closed by this adapter.
    Streaming is always disabled (``stream: false``).
    """

    def __init__(
        self,
        *,
        model: str = _DEFAULT_MODEL,
        base_url: str = _DEFAULT_BASE_URL,
        system_prompt: str = _DEFAULT_SYSTEM_PROMPT,
        temperature: float = 0.0,
        client: Any | None = None,
    ) -> None:
        self._model = model
        self._base_url = base_url
        self._system_prompt = system_prompt
        self._temperature = temperature
        if client is not None:
            self._client = client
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
                    "httpx is required to use OllamaGenerator. "
                    "Install it with: pip install 'ezrag[ollama]'"
                ) from exc
            self._httpx = _httpx
            self._client = _httpx.AsyncClient(base_url=base_url)

    async def generate(self, query: str, context: list[str]) -> str:
        """Generate a response given a query and context passages."""
        context_text = "\n".join(context)
        user_content = f"Context:\n{context_text}\n\nQuestion:\n{query}"
        prompt = f"{self._system_prompt}\n{user_content}" if self._system_prompt else user_content

        payload = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": self._temperature},
        }

        _httpx = self._httpx
        try:
            response = await self._client.post("/api/generate", json=payload)
            response.raise_for_status()
            data = response.json()
            result = data.get("response")
            if not isinstance(result, str):
                raise PipelineError("invalid Ollama response: missing or invalid 'response' key")
            return result
        except PipelineError:
            raise
        except Exception as exc:
            if _httpx is not None and isinstance(exc, _httpx.RequestError):
                raise PipelineError(f"Ollama request failed: {exc}") from exc
            if _httpx is not None and isinstance(exc, _httpx.HTTPStatusError):
                raise PipelineError(
                    f"Ollama returned HTTP {exc.response.status_code}: {exc.response.text[:200]}"
                ) from exc
            raise PipelineError(f"invalid Ollama response: {exc}") from exc
