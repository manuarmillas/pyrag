"""OpenAIGenerator: GeneratorPort and StreamingGeneratorPort adapter using AsyncOpenAI chat completions."""
from __future__ import annotations

from typing import Any, AsyncIterator

from ezrag.core.errors import MissingDependencyError, PipelineError

_DEFAULT_SYSTEM_PROMPT = "You are a helpful RAG assistant."


class OpenAIGenerator:
    """Implements GeneratorPort and StreamingGeneratorPort using the OpenAI chat completions API.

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
                    "Install it with: pip install 'ezrag[openai]'"
                ) from exc
            self._client = AsyncOpenAI(api_key=api_key)

    def _build_messages_and_kwargs(
        self, query: str, context: list[str]
    ) -> tuple[list[dict[str, str]], dict[str, Any]]:
        """Build shared messages and kwargs for both generate() and generate_stream()."""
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
        return messages, kwargs

    async def generate(self, query: str, context: list[str]) -> str:
        """Generate a response given a query and context passages."""
        try:
            _, kwargs = self._build_messages_and_kwargs(query, context)
            response = await self._client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content
            return content if content is not None else ""
        except (PipelineError, MissingDependencyError):
            raise
        except Exception as exc:
            raise PipelineError(str(exc)) from exc

    async def generate_stream(self, query: str, context: list[str]) -> AsyncIterator[str]:
        """Stream a response token by token using the OpenAI streaming API."""
        try:
            _, kwargs = self._build_messages_and_kwargs(query, context)
            kwargs["stream"] = True
            stream = self._client.chat.completions.create(**kwargs)
            async for chunk in stream:
                content = chunk.choices[0].delta.content
                if content:
                    yield content
        except (PipelineError, MissingDependencyError):
            raise
        except Exception as exc:
            raise PipelineError(str(exc)) from exc
