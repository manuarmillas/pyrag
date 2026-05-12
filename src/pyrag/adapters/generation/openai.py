"""OpenAIGenerator: GeneratorPort adapter using AsyncOpenAI chat completions."""
from __future__ import annotations

from typing import Any

from pyrag.core.errors import MissingDependencyError, PipelineError

_DEFAULT_SYSTEM_PROMPT = "You are a helpful RAG assistant."


class OpenAIGenerator:
    """Implements GeneratorPort using the OpenAI chat completions API.

    The ``openai`` package is imported lazily inside the constructor.
    Pass an explicit ``client`` to bypass the import entirely (unit tests).
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        system_prompt: str = _DEFAULT_SYSTEM_PROMPT,
        max_tokens: int | None = None,
        temperature: float = 0.0,
        client: Any | None = None,
    ) -> None:
        self._model = model
        self._system_prompt = system_prompt
        self._max_tokens = max_tokens
        self._temperature = temperature

        if client is not None:
            self._client = client
        else:
            try:
                from openai import AsyncOpenAI  # type: ignore[import]
            except ImportError as exc:
                raise MissingDependencyError(
                    "openai is required to use OpenAIGenerator. "
                    "Install it with: pip install 'pyrag[openai]'"
                ) from exc
            self._client = AsyncOpenAI(api_key=api_key)

    async def generate(self, query: str, context: list[str]) -> str:
        """Generate a response given a query and context passages."""
        try:
            context_text = "\n".join(context)
            user_content = f"Context:\n{context_text}\n\nQuestion:\n{query}"
            messages: list[dict[str, str]] = [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": user_content},
            ]
            kwargs: dict[str, Any] = {
                "model": self._model,
                "messages": messages,
                "temperature": self._temperature,
            }
            if self._max_tokens is not None:
                kwargs["max_tokens"] = self._max_tokens

            response = await self._client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content
            return content if content is not None else ""
        except (PipelineError, MissingDependencyError):
            raise
        except Exception as exc:
            raise PipelineError(str(exc)) from exc
