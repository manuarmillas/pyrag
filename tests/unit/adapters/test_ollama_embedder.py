"""TDD tests for OllamaEmbedder adapter."""
from __future__ import annotations

import sys
import importlib

import pytest
import httpx


# ---------------------------------------------------------------------------
# beta-optional-deps-hardening: Task 1.1 — import-safety and missing-dep tests
# ---------------------------------------------------------------------------


def test_ollama_embedder_module_imports_cleanly_without_httpx() -> None:
    """pyrag.adapters.embeddings.ollama must import without raising when httpx is masked."""
    mod_key = "pyrag.adapters.embeddings.ollama"
    original = sys.modules.pop(mod_key, None)
    try:
        with pytest.MonkeyPatch().context() as mp:
            mp.setitem(sys.modules, "httpx", None)
            # Import must NOT raise — lazy import design
            mod = importlib.import_module(mod_key)
            assert hasattr(mod, "OllamaEmbedder")
    finally:
        # Restore module state
        if original is not None:
            sys.modules[mod_key] = original
        elif mod_key in sys.modules:
            del sys.modules[mod_key]


def test_ollama_embedder_raises_missing_dependency_error_when_httpx_absent() -> None:
    """OllamaEmbedder() must raise MissingDependencyError with pyrag[ollama] hint when httpx absent."""
    from pyrag.core.errors import MissingDependencyError

    mod_key = "pyrag.adapters.embeddings.ollama"
    original = sys.modules.pop(mod_key, None)
    try:
        with pytest.MonkeyPatch().context() as mp:
            mp.setitem(sys.modules, "httpx", None)
            mod = importlib.import_module(mod_key)
            with pytest.raises(MissingDependencyError, match="pyrag\\[ollama\\]"):
                mod.OllamaEmbedder()
    finally:
        if original is not None:
            sys.modules[mod_key] = original
        elif mod_key in sys.modules:
            del sys.modules[mod_key]


def test_ollama_embedder_missing_dependency_error_is_import_error() -> None:
    """MissingDependencyError raised by OllamaEmbedder must also be an ImportError."""
    mod_key = "pyrag.adapters.embeddings.ollama"
    original = sys.modules.pop(mod_key, None)
    try:
        with pytest.MonkeyPatch().context() as mp:
            mp.setitem(sys.modules, "httpx", None)
            mod = importlib.import_module(mod_key)
            with pytest.raises(ImportError):
                mod.OllamaEmbedder()
    finally:
        if original is not None:
            sys.modules[mod_key] = original
        elif mod_key in sys.modules:
            del sys.modules[mod_key]


# ---------------------------------------------------------------------------
# Phase 1: Constructor and package export tests
# ---------------------------------------------------------------------------


def test_ollama_embedder_default_base_url() -> None:
    """OllamaEmbedder defaults to http://localhost:11434."""
    from pyrag.adapters.embeddings.ollama import OllamaEmbedder

    embedder = OllamaEmbedder(client=httpx.AsyncClient())
    assert embedder._base_url == "http://localhost:11434"


def test_ollama_embedder_injected_client_is_used() -> None:
    """OllamaEmbedder stores the injected client."""
    custom_client = httpx.AsyncClient()
    from pyrag.adapters.embeddings.ollama import OllamaEmbedder

    embedder = OllamaEmbedder(client=custom_client)
    assert embedder._client is custom_client


def test_ollama_embedder_exported_from_adapters_embeddings() -> None:
    """OllamaEmbedder is importable from pyrag.adapters.embeddings and is a class."""
    from pyrag.adapters.embeddings import OllamaEmbedder
    import inspect

    assert inspect.isclass(OllamaEmbedder)
    assert OllamaEmbedder.__name__ == "OllamaEmbedder"


# ---------------------------------------------------------------------------
# Phase 2: embed_query success path
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_embed_query_posts_to_api_embeddings_and_returns_floats(
    respx_mock: object,
) -> None:
    """embed_query POSTs to /api/embeddings and returns list[float]."""
    import respx
    from httpx import Response

    with respx.mock:
        respx.post("http://localhost:11434/api/embeddings").mock(
            return_value=Response(200, json={"embedding": [0.1, 0.2, 0.3]})
        )
        from pyrag.adapters.embeddings.ollama import OllamaEmbedder

        embedder = OllamaEmbedder()
        result = await embedder.embed_query("hello")

    assert result == [0.1, 0.2, 0.3]


@pytest.mark.asyncio
async def test_embed_query_sends_correct_model_and_prompt() -> None:
    """embed_query sends model and prompt in request body."""
    import respx
    from httpx import Response
    import json

    captured_body: dict = {}

    def capture(request: httpx.Request) -> Response:
        nonlocal captured_body
        captured_body = json.loads(request.content)
        return Response(200, json={"embedding": [0.5]})

    with respx.mock:
        respx.post("http://localhost:11434/api/embeddings").mock(side_effect=capture)
        from pyrag.adapters.embeddings.ollama import OllamaEmbedder

        embedder = OllamaEmbedder(model="nomic-embed-text")
        await embedder.embed_query("test input")

    assert captured_body["model"] == "nomic-embed-text"
    assert captured_body["prompt"] == "test input"


# ---------------------------------------------------------------------------
# Phase 2: embed_documents sequential tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_embed_documents_makes_n_sequential_requests() -> None:
    """embed_documents makes one request per text and returns N vectors."""
    import respx
    from httpx import Response

    call_count = 0

    def count_call(request: httpx.Request) -> Response:
        nonlocal call_count
        call_count += 1
        return Response(200, json={"embedding": [float(call_count)]})

    with respx.mock:
        respx.post("http://localhost:11434/api/embeddings").mock(side_effect=count_call)
        from pyrag.adapters.embeddings.ollama import OllamaEmbedder

        embedder = OllamaEmbedder()
        result = await embedder.embed_documents(["doc1", "doc2", "doc3"])

    assert call_count == 3
    assert len(result) == 3


@pytest.mark.asyncio
async def test_embed_documents_preserves_order() -> None:
    """embed_documents returns embeddings in same order as input texts."""
    import respx
    from httpx import Response
    import json

    prompts_received: list[str] = []

    def record_and_respond(request: httpx.Request) -> Response:
        body = json.loads(request.content)
        prompts_received.append(body["prompt"])
        idx = len(prompts_received)
        return Response(200, json={"embedding": [float(idx) * 10]})

    with respx.mock:
        respx.post("http://localhost:11434/api/embeddings").mock(
            side_effect=record_and_respond
        )
        from pyrag.adapters.embeddings.ollama import OllamaEmbedder

        embedder = OllamaEmbedder()
        result = await embedder.embed_documents(["first", "second"])

    assert prompts_received == ["first", "second"]
    assert result[0] == [10.0]
    assert result[1] == [20.0]


# ---------------------------------------------------------------------------
# Phase 2: Error translation tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_embed_query_translates_request_error_to_embedding_error() -> None:
    """httpx.RequestError is translated to EmbeddingError."""
    import respx
    from pyrag.core.errors import EmbeddingError

    with respx.mock:
        respx.post("http://localhost:11434/api/embeddings").mock(
            side_effect=httpx.ConnectError("connection refused")
        )
        from pyrag.adapters.embeddings.ollama import OllamaEmbedder

        embedder = OllamaEmbedder()
        with pytest.raises(EmbeddingError):
            await embedder.embed_query("fail")


@pytest.mark.asyncio
async def test_embed_query_translates_http_status_error_to_embedding_error() -> None:
    """Non-2xx HTTP response is translated to EmbeddingError."""
    import respx
    from httpx import Response
    from pyrag.core.errors import EmbeddingError

    with respx.mock:
        respx.post("http://localhost:11434/api/embeddings").mock(
            return_value=Response(500, text="Internal Server Error")
        )
        from pyrag.adapters.embeddings.ollama import OllamaEmbedder

        embedder = OllamaEmbedder()
        with pytest.raises(EmbeddingError):
            await embedder.embed_query("fail")


@pytest.mark.asyncio
async def test_embed_query_translates_invalid_json_to_embedding_error() -> None:
    """Missing embedding key in response is translated to EmbeddingError."""
    import respx
    from httpx import Response
    from pyrag.core.errors import EmbeddingError

    with respx.mock:
        respx.post("http://localhost:11434/api/embeddings").mock(
            return_value=Response(200, json={"wrong_key": "no embedding here"})
        )
        from pyrag.adapters.embeddings.ollama import OllamaEmbedder

        embedder = OllamaEmbedder()
        with pytest.raises(EmbeddingError, match="invalid Ollama response"):
            await embedder.embed_query("fail")
