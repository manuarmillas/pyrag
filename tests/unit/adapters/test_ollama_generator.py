"""TDD tests for OllamaGenerator adapter."""
from __future__ import annotations

import json
import sys
import importlib

import pytest
import httpx


# ---------------------------------------------------------------------------
# beta-optional-deps-hardening: Task 1.2 — import-safety and missing-dep tests
# ---------------------------------------------------------------------------


def test_ollama_generator_module_imports_cleanly_without_httpx() -> None:
    """pyrag.adapters.generation.ollama must import without raising when httpx is masked."""
    mod_key = "pyrag.adapters.generation.ollama"
    original = sys.modules.pop(mod_key, None)
    try:
        with pytest.MonkeyPatch().context() as mp:
            mp.setitem(sys.modules, "httpx", None)
            mod = importlib.import_module(mod_key)
            assert hasattr(mod, "OllamaGenerator")
    finally:
        if original is not None:
            sys.modules[mod_key] = original
        elif mod_key in sys.modules:
            del sys.modules[mod_key]


def test_ollama_generator_raises_missing_dependency_error_when_httpx_absent() -> None:
    """OllamaGenerator() must raise MissingDependencyError with pyrag[ollama] hint when httpx absent."""
    from pyrag.core.errors import MissingDependencyError

    mod_key = "pyrag.adapters.generation.ollama"
    original = sys.modules.pop(mod_key, None)
    try:
        with pytest.MonkeyPatch().context() as mp:
            mp.setitem(sys.modules, "httpx", None)
            mod = importlib.import_module(mod_key)
            with pytest.raises(MissingDependencyError, match="pyrag\\[ollama\\]"):
                mod.OllamaGenerator()
    finally:
        if original is not None:
            sys.modules[mod_key] = original
        elif mod_key in sys.modules:
            del sys.modules[mod_key]


def test_ollama_generator_missing_dependency_error_is_import_error() -> None:
    """MissingDependencyError raised by OllamaGenerator must also be an ImportError."""
    mod_key = "pyrag.adapters.generation.ollama"
    original = sys.modules.pop(mod_key, None)
    try:
        with pytest.MonkeyPatch().context() as mp:
            mp.setitem(sys.modules, "httpx", None)
            mod = importlib.import_module(mod_key)
            with pytest.raises(ImportError):
                mod.OllamaGenerator()
    finally:
        if original is not None:
            sys.modules[mod_key] = original
        elif mod_key in sys.modules:
            del sys.modules[mod_key]


# ---------------------------------------------------------------------------
# Phase 1: Constructor and package export tests
# ---------------------------------------------------------------------------


def test_ollama_generator_default_base_url() -> None:
    """OllamaGenerator defaults to http://localhost:11434."""
    from pyrag.adapters.generation.ollama import OllamaGenerator

    gen = OllamaGenerator(client=httpx.AsyncClient())
    assert gen._base_url == "http://localhost:11434"


def test_ollama_generator_injected_client_is_used() -> None:
    """OllamaGenerator stores the injected client."""
    custom_client = httpx.AsyncClient()
    from pyrag.adapters.generation.ollama import OllamaGenerator

    gen = OllamaGenerator(client=custom_client)
    assert gen._client is custom_client


def test_ollama_generator_exported_from_adapters_generation() -> None:
    """OllamaGenerator is importable from pyrag.adapters.generation and is a class."""
    from pyrag.adapters.generation import OllamaGenerator
    import inspect

    assert inspect.isclass(OllamaGenerator)
    assert OllamaGenerator.__name__ == "OllamaGenerator"


# ---------------------------------------------------------------------------
# Phase 3: generate() success path
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_generate_posts_to_api_generate_and_returns_string() -> None:
    """generate() POSTs to /api/generate and returns the response string."""
    import respx
    from httpx import Response

    with respx.mock:
        respx.post("http://localhost:11434/api/generate").mock(
            return_value=Response(200, json={"response": "The answer is 42."})
        )
        from pyrag.adapters.generation.ollama import OllamaGenerator

        gen = OllamaGenerator()
        result = await gen.generate("What is the answer?", ["Context: 42 is the answer."])

    assert result == "The answer is 42."


@pytest.mark.asyncio
async def test_generate_payload_includes_stream_false() -> None:
    """generate() always includes stream=false in the request payload."""
    import respx
    from httpx import Response

    captured_body: dict = {}

    def capture(request: httpx.Request) -> Response:
        nonlocal captured_body
        captured_body = json.loads(request.content)
        return Response(200, json={"response": "ok"})

    with respx.mock:
        respx.post("http://localhost:11434/api/generate").mock(side_effect=capture)
        from pyrag.adapters.generation.ollama import OllamaGenerator

        gen = OllamaGenerator()
        await gen.generate("q", ["ctx"])

    assert captured_body["stream"] is False


@pytest.mark.asyncio
async def test_generate_formats_context_and_question_in_prompt() -> None:
    """generate() formats prompt as Context:\\n...\\n\\nQuestion:\\n..."""
    import respx
    from httpx import Response

    captured_body: dict = {}

    def capture(request: httpx.Request) -> Response:
        nonlocal captured_body
        captured_body = json.loads(request.content)
        return Response(200, json={"response": "answer"})

    with respx.mock:
        respx.post("http://localhost:11434/api/generate").mock(side_effect=capture)
        from pyrag.adapters.generation.ollama import OllamaGenerator

        gen = OllamaGenerator(system_prompt="")
        await gen.generate("What?", ["Passage A", "Passage B"])

    prompt = captured_body["prompt"]
    assert "Context:\nPassage A\nPassage B" in prompt
    assert "Question:\nWhat?" in prompt


@pytest.mark.asyncio
async def test_generate_prepends_system_prompt_when_set() -> None:
    """generate() prepends system prompt to the prompt when system_prompt is set."""
    import respx
    from httpx import Response

    captured_body: dict = {}

    def capture(request: httpx.Request) -> Response:
        nonlocal captured_body
        captured_body = json.loads(request.content)
        return Response(200, json={"response": "answer"})

    with respx.mock:
        respx.post("http://localhost:11434/api/generate").mock(side_effect=capture)
        from pyrag.adapters.generation.ollama import OllamaGenerator

        gen = OllamaGenerator(system_prompt="You are a helpful RAG assistant.")
        await gen.generate("Q?", ["ctx"])

    prompt = captured_body["prompt"]
    assert prompt.startswith("You are a helpful RAG assistant.")


@pytest.mark.asyncio
async def test_generate_forwards_temperature_in_options() -> None:
    """generate() forwards temperature in options payload."""
    import respx
    from httpx import Response

    captured_body: dict = {}

    def capture(request: httpx.Request) -> Response:
        nonlocal captured_body
        captured_body = json.loads(request.content)
        return Response(200, json={"response": "answer"})

    with respx.mock:
        respx.post("http://localhost:11434/api/generate").mock(side_effect=capture)
        from pyrag.adapters.generation.ollama import OllamaGenerator

        gen = OllamaGenerator(temperature=0.7)
        await gen.generate("Q?", ["ctx"])

    assert captured_body["options"]["temperature"] == 0.7


# ---------------------------------------------------------------------------
# Phase 3: Error translation tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_generate_translates_request_error_to_pipeline_error() -> None:
    """httpx.RequestError is translated to PipelineError."""
    import respx
    from pyrag.core.errors import PipelineError

    with respx.mock:
        respx.post("http://localhost:11434/api/generate").mock(
            side_effect=httpx.ConnectError("connection refused")
        )
        from pyrag.adapters.generation.ollama import OllamaGenerator

        gen = OllamaGenerator()
        with pytest.raises(PipelineError):
            await gen.generate("fail", [])


@pytest.mark.asyncio
async def test_generate_translates_http_status_error_to_pipeline_error() -> None:
    """Non-2xx HTTP response is translated to PipelineError."""
    import respx
    from httpx import Response
    from pyrag.core.errors import PipelineError

    with respx.mock:
        respx.post("http://localhost:11434/api/generate").mock(
            return_value=Response(500, text="Internal Server Error")
        )
        from pyrag.adapters.generation.ollama import OllamaGenerator

        gen = OllamaGenerator()
        with pytest.raises(PipelineError):
            await gen.generate("fail", [])


@pytest.mark.asyncio
async def test_generate_translates_missing_response_key_to_pipeline_error() -> None:
    """Missing 'response' key in payload is translated to PipelineError."""
    import respx
    from httpx import Response
    from pyrag.core.errors import PipelineError

    with respx.mock:
        respx.post("http://localhost:11434/api/generate").mock(
            return_value=Response(200, json={"wrong_key": "no response here"})
        )
        from pyrag.adapters.generation.ollama import OllamaGenerator

        gen = OllamaGenerator()
        with pytest.raises(PipelineError, match="invalid Ollama response"):
            await gen.generate("fail", [])
