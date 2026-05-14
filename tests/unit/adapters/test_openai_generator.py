"""TDD tests for OpenAIGenerator adapter."""
from __future__ import annotations

import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Phase 1: missing-dependency and constructor tests
# ---------------------------------------------------------------------------


def test_openai_generator_raises_missing_dependency_when_openai_not_installed() -> None:
    """When openai package is absent, MissingDependencyError is raised on init."""
    from ezrag.core.errors import MissingDependencyError

    with patch.dict(sys.modules, {"openai": None}):
        from importlib import reload

        import ezrag.adapters.generation.openai as _mod

        reload(_mod)
        with pytest.raises(MissingDependencyError, match="openai"):
            _mod.OpenAIGenerator()


def test_openai_generator_uses_injected_client_without_import() -> None:
    """Constructor with injected client stores the default model string."""
    mock_client = MagicMock()
    from ezrag.adapters.generation.openai import OpenAIGenerator

    generator = OpenAIGenerator(client=mock_client)
    assert generator._model == "gpt-4o-mini"


# ---------------------------------------------------------------------------
# Phase 3: generate success paths
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_generate_returns_content_string() -> None:
    """generate returns the text from choices[0].message.content."""
    mock_client = MagicMock()
    response = MagicMock()
    response.choices = [MagicMock(message=MagicMock(content="The answer is 42."))]
    mock_client.chat.completions.create = AsyncMock(return_value=response)

    from ezrag.adapters.generation.openai import OpenAIGenerator

    generator = OpenAIGenerator(client=mock_client)
    result = await generator.generate("What is the answer?", ["Context about 42."])

    assert result == "The answer is 42."


@pytest.mark.asyncio
async def test_generate_returns_empty_string_when_content_is_none() -> None:
    """generate returns '' when choices[0].message.content is None."""
    mock_client = MagicMock()
    response = MagicMock()
    response.choices = [MagicMock(message=MagicMock(content=None))]
    mock_client.chat.completions.create = AsyncMock(return_value=response)

    from ezrag.adapters.generation.openai import OpenAIGenerator

    generator = OpenAIGenerator(client=mock_client)
    result = await generator.generate("query", ["context"])

    assert result == ""


@pytest.mark.asyncio
async def test_generate_puts_system_prompt_first() -> None:
    """generate sends system message before user message."""
    mock_client = MagicMock()
    response = MagicMock()
    response.choices = [MagicMock(message=MagicMock(content="ok"))]
    mock_client.chat.completions.create = AsyncMock(return_value=response)

    system_prompt = "You are a helpful RAG assistant."
    from ezrag.adapters.generation.openai import OpenAIGenerator

    generator = OpenAIGenerator(system_prompt=system_prompt, client=mock_client)
    await generator.generate("question", ["ctx"])

    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    messages = call_kwargs["messages"]
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == system_prompt
    assert messages[1]["role"] == "user"


@pytest.mark.asyncio
async def test_generate_includes_context_and_query_in_user_message() -> None:
    """User message contains context sections and query."""
    mock_client = MagicMock()
    response = MagicMock()
    response.choices = [MagicMock(message=MagicMock(content="answer"))]
    mock_client.chat.completions.create = AsyncMock(return_value=response)

    from ezrag.adapters.generation.openai import OpenAIGenerator

    generator = OpenAIGenerator(client=mock_client)
    await generator.generate("What is X?", ["fact one", "fact two"])

    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    user_content: str = call_kwargs["messages"][1]["content"]
    assert "fact one" in user_content
    assert "fact two" in user_content
    assert "What is X?" in user_content


@pytest.mark.asyncio
async def test_generate_formats_context_and_query_correctly() -> None:
    """User message follows 'Context:\\n...\\n\\nQuestion:\\n...' format."""
    mock_client = MagicMock()
    response = MagicMock()
    response.choices = [MagicMock(message=MagicMock(content="r"))]
    mock_client.chat.completions.create = AsyncMock(return_value=response)

    from ezrag.adapters.generation.openai import OpenAIGenerator

    generator = OpenAIGenerator(client=mock_client)
    await generator.generate("my query", ["ctx section"])

    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    user_content: str = call_kwargs["messages"][1]["content"]
    assert user_content == "Context:\nctx section\n\nQuestion:\nmy query"


@pytest.mark.asyncio
async def test_generate_passes_model_to_sdk() -> None:
    """generate forwards the configured model name to the SDK."""
    mock_client = MagicMock()
    response = MagicMock()
    response.choices = [MagicMock(message=MagicMock(content="ok"))]
    mock_client.chat.completions.create = AsyncMock(return_value=response)

    from ezrag.adapters.generation.openai import OpenAIGenerator

    generator = OpenAIGenerator(model="gpt-4o-mini", client=mock_client)
    await generator.generate("q", ["c"])

    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["model"] == "gpt-4o-mini"


@pytest.mark.asyncio
async def test_generate_wraps_sdk_exception_in_pipeline_error() -> None:
    """SDK exceptions are wrapped in PipelineError."""
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(side_effect=RuntimeError("chat boom"))

    from ezrag.adapters.generation.openai import OpenAIGenerator
    from ezrag.core.errors import PipelineError

    generator = OpenAIGenerator(client=mock_client)
    with pytest.raises(PipelineError, match="chat boom"):
        await generator.generate("query", ["context"])


# ---------------------------------------------------------------------------
# Phase 3 streaming: generate_stream tests (3.1 RED → 3.2 GREEN)
# ---------------------------------------------------------------------------


def _make_async_stream(chunks: list[str]):
    """Build a fake async stream from a list of content strings."""

    async def _aiter():
        for content in chunks:
            chunk = MagicMock()
            chunk.choices = [MagicMock(delta=MagicMock(content=content))]
            yield chunk

    class FakeAsyncStream:
        def __aiter__(self):
            return _aiter()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    return FakeAsyncStream()


@pytest.mark.asyncio
async def test_generate_stream_calls_sdk_with_stream_true() -> None:
    """generate_stream invokes the OpenAI SDK with stream=True."""
    mock_client = MagicMock()
    mock_client.chat.completions.create = MagicMock(return_value=_make_async_stream(["hello"]))

    from ezrag.adapters.generation.openai import OpenAIGenerator

    generator = OpenAIGenerator(client=mock_client)
    async for _ in generator.generate_stream("q", ["ctx"]):
        pass

    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs.get("stream") is True


@pytest.mark.asyncio
async def test_generate_stream_yields_ordered_truthy_chunks() -> None:
    """generate_stream yields non-empty delta content in order."""
    mock_client = MagicMock()
    mock_client.chat.completions.create = MagicMock(
        return_value=_make_async_stream(["Hello", " ", "world"])
    )

    from ezrag.adapters.generation.openai import OpenAIGenerator

    generator = OpenAIGenerator(client=mock_client)
    tokens: list[str] = []
    async for token in generator.generate_stream("q", ["ctx"]):
        tokens.append(token)

    assert tokens == ["Hello", " ", "world"]


@pytest.mark.asyncio
async def test_generate_stream_skips_none_and_empty_chunks() -> None:
    """generate_stream skips chunks where delta.content is None or empty."""

    async def _aiter_with_none():
        for content in [None, "", "real"]:
            chunk = MagicMock()
            chunk.choices = [MagicMock(delta=MagicMock(content=content))]
            yield chunk

    class FakeStreamWithNone:
        def __aiter__(self):
            return _aiter_with_none()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    mock_client = MagicMock()
    mock_client.chat.completions.create = MagicMock(return_value=FakeStreamWithNone())

    from ezrag.adapters.generation.openai import OpenAIGenerator

    generator = OpenAIGenerator(client=mock_client)
    tokens: list[str] = []
    async for token in generator.generate_stream("q", ["ctx"]):
        tokens.append(token)

    assert tokens == ["real"]


@pytest.mark.asyncio
async def test_generate_stream_wraps_failure_in_pipeline_error() -> None:
    """generate_stream wraps stream-level exceptions in PipelineError."""
    mock_client = MagicMock()
    mock_client.chat.completions.create = MagicMock(
        side_effect=RuntimeError("stream exploded")
    )

    from ezrag.adapters.generation.openai import OpenAIGenerator
    from ezrag.core.errors import PipelineError

    generator = OpenAIGenerator(client=mock_client)
    with pytest.raises(PipelineError, match="stream exploded"):
        async for _ in generator.generate_stream("q", ["ctx"]):
            pass
