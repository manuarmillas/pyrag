"""OllamaGenerator: GeneratorPort adapter using httpx.AsyncClient."""
from __future__ import annotations

import httpx

from pyrag.core.errors import PipelineError

_DEFAULT_BASE_URL = "http://localhost:11434"
_DEFAULT_MODEL = "llama3.2"
_DEFAULT_SYSTEM_PROMPT = "You are a helpful RAG assistant."


class OllamaGenerator:
    """Implements GeneratorPort using the Ollama /api/generate REST endpoint.

    Pass an explicit ``client`` to control lifecycle (e.g. in tests).
    When ``client`` is None, an internal client is created with ``base_url``.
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
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._model = model
        self._base_url = base_url
        self._system_prompt = system_prompt
        self._temperature = temperature
        self._client = client if client is not None else httpx.AsyncClient(base_url=base_url)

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
        except httpx.RequestError as exc:
            raise PipelineError(f"Ollama request failed: {exc}") from exc
        except httpx.HTTPStatusError as exc:
            raise PipelineError(
                f"Ollama returned HTTP {exc.response.status_code}: {exc.response.text[:200]}"
            ) from exc
        except Exception as exc:
            raise PipelineError(f"invalid Ollama response: {exc}") from exc
