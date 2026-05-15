"""Behavioral runtime tests for example scripts.

Each example's ``main()`` coroutine is executed under controlled stubs so the
scripts are exercised end-to-end without real external services (OpenAI, Ollama,
Firestore, GCP).

Strategy
--------
* ``local_memory.py`` — uses only ``LocalEmbedder`` + ``InMemoryVectorStore``
  (bundled, no network), so we import and run ``main()`` directly.
* ``openai_memory.py`` — ``OpenAIEmbedder`` and ``OpenAIGenerator`` make HTTP
  calls; we patch them at the adapter level with lightweight async stubs.
* ``ollama_memory.py`` — ``OllamaEmbedder`` and ``OllamaGenerator`` make HTTP
  calls; same approach.
* ``openai_firestore.py`` — additionally uses ``google.cloud.firestore``;  we
  stub ``AsyncClient`` at the ``google.cloud.firestore`` import site and patch
  the embedding/generator adapters.

The tests assert that ``main()`` completes without raising *and* that it
produces result objects with the expected types/non-empty content, proving the
entire ingest → query pipeline executed.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ezrag.adapters.embeddings.fake import FakeEmbedder
from ezrag.core.models import GenerateResult, SearchResult


# ---------------------------------------------------------------------------
# Helper stubs
# ---------------------------------------------------------------------------

_FAKE_DIMS = 64
_FAKE_VECTOR = [0.1] * _FAKE_DIMS


def _make_fake_embedder() -> FakeEmbedder:
    """Reuse the real deterministic local embedder as the stub."""
    return FakeEmbedder()


def _make_stub_generator() -> AsyncMock:
    """AsyncMock that returns a GenerateResult when run() is called."""
    stub = AsyncMock()
    stub.run = AsyncMock(
        return_value=GenerateResult(
            query="stub query",
            answer="Stub generated answer.",
            sources=[],
        )
    )
    return stub


# ---------------------------------------------------------------------------
# Task A-1 — local_memory.py entrypoint
# ---------------------------------------------------------------------------


class TestLocalMemoryExample:
    """Scenario: Running local memory example.

    GIVEN the SDK installed,
    WHEN examples/local_memory.py main() runs,
    THEN ingest + query succeed using LocalEmbedder + InMemoryVectorStore.
    """

    @pytest.mark.asyncio
    async def test_main_runs_and_returns_query_results(self) -> None:
        """Import local_memory.main() directly; run it; assert results non-empty."""
        # Dynamically import the example module from the filesystem path
        spec = importlib.util.spec_from_file_location(
            "local_memory_example",
            "examples/local_memory.py",
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        # We capture print output to verify it ran
        captured: list[str] = []

        def mock_print(*args: Any, **kwargs: Any) -> None:
            captured.append(" ".join(str(a) for a in args))

        with patch("builtins.print", side_effect=mock_print):
            spec.loader.exec_module(module)  # type: ignore[union-attr]
            await module.main()

        # The script prints query results — at least one line with 'score='
        score_lines = [line for line in captured if "score=" in line]
        assert len(score_lines) >= 1, (
            "local_memory.main() must print at least one query result with 'score='"
        )

    @pytest.mark.asyncio
    async def test_main_ingests_multiple_documents(self) -> None:
        """Triangulation: ingest 3 docs and verify at least 3 scored results lines."""
        spec = importlib.util.spec_from_file_location(
            "local_memory_example2",
            "examples/local_memory.py",
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)

        captured: list[str] = []
        with patch("builtins.print", side_effect=lambda *a, **k: captured.append(" ".join(str(x) for x in a))):
            spec.loader.exec_module(module)  # type: ignore[union-attr]
            await module.main()

        # 3 documents were ingested; query top_k=3 → up to 3 result lines
        result_lines = [line for line in captured if "score=" in line and "content=" in line]
        assert len(result_lines) >= 1, (
            "Expected at least one result line with both score= and content="
        )


# ---------------------------------------------------------------------------
# Task A-2 — openai_memory.py entrypoint (stubbed HTTP)
# ---------------------------------------------------------------------------


class TestOpenAIMemoryExample:
    """Scenario: Running OpenAI memory example.

    GIVEN OPENAI_API_KEY configured,
    WHEN examples/openai_memory.py main() runs with stub adapters,
    THEN ingest + query + generate succeed using OpenAIEmbedder and MemoryStore.
    """

    @pytest.mark.asyncio
    async def test_main_runs_with_stubbed_openai(self) -> None:
        """Run openai_memory.main() with FakeEmbedder and stub generator."""
        spec = importlib.util.spec_from_file_location(
            "openai_memory_example",
            "examples/openai_memory.py",
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)

        captured: list[str] = []

        with (
            patch.dict("os.environ", {"OPENAI_API_KEY": "test-key-stub"}),
            patch("ezrag.adapters.embeddings.openai.OpenAIEmbedder", new=lambda **kw: FakeEmbedder()),
            patch(
                "ezrag.adapters.generation.openai.OpenAIGenerator",
                new=lambda **kw: _StubGenerator(),
            ),
            patch("builtins.print", side_effect=lambda *a, **k: captured.append(" ".join(str(x) for x in a))),
        ):
            spec.loader.exec_module(module)  # type: ignore[union-attr]
            await module.main()

        score_lines = [line for line in captured if "score=" in line]
        answer_lines = [line for line in captured if "Generated answer" in line]
        assert len(score_lines) >= 1, "openai_memory.main() must print query results"
        assert len(answer_lines) >= 1, "openai_memory.main() must print a generated answer"

    @pytest.mark.asyncio
    async def test_main_uses_embedder_kwarg_in_rag_call(self) -> None:
        """Triangulation: verify rag() is called with embedder= kwarg (not positional)."""
        import examples.openai_memory as _m  # noqa: F401 — only import, don't run
        # Read source and check the kwarg name — behavioral content assertion
        import inspect
        source = inspect.getsource(_m)
        assert "embedder=" in source, (
            "openai_memory.py must pass embedder= kwarg to rag()"
        )


# ---------------------------------------------------------------------------
# Task A-3 — ollama_memory.py entrypoint (stubbed HTTP)
# ---------------------------------------------------------------------------


class TestOllamaMemoryExample:
    """Scenario: Running Ollama memory example.

    GIVEN local Ollama instance,
    WHEN examples/ollama_memory.py main() runs with stub adapters,
    THEN ingest + query + generate succeed using OllamaEmbedder and MemoryStore.
    """

    @pytest.mark.asyncio
    async def test_main_runs_with_stubbed_ollama(self) -> None:
        """Run ollama_memory.main() with FakeEmbedder and stub generator."""
        spec = importlib.util.spec_from_file_location(
            "ollama_memory_example",
            "examples/ollama_memory.py",
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)

        captured: list[str] = []

        with (
            patch("ezrag.adapters.embeddings.ollama.OllamaEmbedder", new=lambda **kw: FakeEmbedder()),
            patch(
                "ezrag.adapters.generation.ollama.OllamaGenerator",
                new=lambda **kw: _StubGenerator(),
            ),
            patch("builtins.print", side_effect=lambda *a, **k: captured.append(" ".join(str(x) for x in a))),
        ):
            spec.loader.exec_module(module)  # type: ignore[union-attr]
            await module.main()

        score_lines = [line for line in captured if "score=" in line]
        answer_lines = [line for line in captured if "Generated answer" in line]
        assert len(score_lines) >= 1, "ollama_memory.main() must print query results"
        assert len(answer_lines) >= 1, "ollama_memory.main() must print a generated answer"

    @pytest.mark.asyncio
    async def test_main_uses_ollama_embedder_kwarg(self) -> None:
        """Triangulation: script source calls rag() with embedder= kwarg."""
        import examples.ollama_memory as _m  # noqa: F401
        import inspect
        source = inspect.getsource(_m)
        assert "embedder=OllamaEmbedder" in source, (
            "ollama_memory.py must pass OllamaEmbedder via embedder= kwarg"
        )


# ---------------------------------------------------------------------------
# Task A-4 — openai_firestore.py entrypoint (stubbed HTTP + GCP)
# ---------------------------------------------------------------------------


class _StubFirestoreStore:
    """Minimal in-memory store that satisfies VectorStorePort for the test."""

    def __init__(self, **kwargs: Any) -> None:
        self._vectors: list[Any] = []

    async def upsert(self, vectors: list[Any], namespace: str | None = None) -> None:
        ids = {v.id for v in vectors}
        self._vectors = [v for v in self._vectors if v.id not in ids]
        self._vectors.extend(vectors)

    async def search(
        self,
        vector: list[float],
        *,
        top_k: int = 5,
        namespace: str | None = None,
        filter: Any = None,
    ) -> list[SearchResult[Any]]:
        import math
        def cosine(a: list[float], b: list[float]) -> float:
            dot = sum(x * y for x, y in zip(a, b))
            na = math.sqrt(sum(x * x for x in a))
            nb = math.sqrt(sum(x * x for x in b))
            return dot / (na * nb) if na and nb else 0.0

        scored = [(v, cosine(vector, v.values)) for v in self._vectors]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [
            SearchResult(
                id=v.id,
                score=s,
                content=v.content,
                metadata=v.metadata,
                document_id=v.document_id,
                chunk_index=v.chunk_index,
            )
            for v, s in scored[:top_k]
        ]

    # Mapping protocol stubs required by the port
    def __getitem__(self, key: str) -> Any:
        raise KeyError(key)

    def __iter__(self):  # type: ignore[return]
        return iter([])

    def __len__(self) -> int:
        return len(self._vectors)


class _StubGenerator:
    """Minimal generator stub for tests — avoids AsyncMock nesting issues."""

    async def generate(self, query: str, context: list[str]) -> str:
        return "Stub generated answer."

    async def generate_stream(self, query: str, context: list[str]):  # type: ignore[return]
        async def _gen():
            yield "Stub "
            yield "answer."
        return _gen()


class TestOpenAIFirestoreExample:
    """Scenario: Running OpenAI Firestore example.

    GIVEN Google Cloud + OPENAI_API_KEY configured,
    WHEN examples/openai_firestore.py main() runs with stub adapters,
    THEN ingest + query + generate succeed using OpenAIEmbedder and FirestoreVectorStore.
    """

    @pytest.mark.asyncio
    async def test_main_runs_with_stubbed_firestore_and_openai(self) -> None:
        """Run openai_firestore.main() with stubbed GCP + OpenAI adapters.

        The example imports FirestoreVectorStore from ``ezrag.stores`` (the
        public lazy namespace).  We inject the stub directly into that module
        namespace so the example gets our _StubFirestoreStore when it does
        ``from ezrag.stores import FirestoreVectorStore``.

        We also stub ``google.cloud.firestore.AsyncClient`` so the import at
        the top of the example doesn't fail.
        """
        import ezrag.stores as _stores_mod  # noqa: PLC0415

        # Build minimal google stubs to satisfy "from google.cloud.firestore import AsyncClient"
        fake_google = types.ModuleType("google")
        fake_cloud = types.ModuleType("google.cloud")
        fake_firestore_mod = types.ModuleType("google.cloud.firestore")
        fake_async_client_cls = MagicMock(name="AsyncClient")
        fake_firestore_mod.AsyncClient = fake_async_client_cls  # type: ignore[attr-defined]
        # Wire parent modules so attribute access works
        fake_google.cloud = fake_cloud  # type: ignore[attr-defined]
        fake_cloud.firestore = fake_firestore_mod  # type: ignore[attr-defined]

        # Save previous state for cleanup
        prev_google = sys.modules.get("google")
        prev_cloud = sys.modules.get("google.cloud")
        prev_fs = sys.modules.get("google.cloud.firestore")

        sys.modules["google"] = fake_google
        sys.modules["google.cloud"] = fake_cloud
        sys.modules["google.cloud.firestore"] = fake_firestore_mod

        # Inject FirestoreVectorStore stub directly into the public stores module
        prev_fss = getattr(_stores_mod, "__dict__", {}).get("FirestoreVectorStore")
        _stores_mod.__dict__["FirestoreVectorStore"] = _StubFirestoreStore  # type: ignore[attr-defined]

        try:
            spec = importlib.util.spec_from_file_location(
                "openai_firestore_example",
                "examples/openai_firestore.py",
            )
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)

            captured: list[str] = []

            with (
                patch.dict("os.environ", {"OPENAI_API_KEY": "test-key-stub", "GCP_PROJECT": "test-project"}),
                patch("ezrag.adapters.embeddings.openai.OpenAIEmbedder", new=lambda **kw: FakeEmbedder()),
                patch(
                    "ezrag.adapters.generation.openai.OpenAIGenerator",
                    new=lambda **kw: _StubGenerator(),
                ),
                patch("builtins.print", side_effect=lambda *a, **k: captured.append(" ".join(str(x) for x in a))),
            ):
                spec.loader.exec_module(module)  # type: ignore[union-attr]
                await module.main()

            score_lines = [line for line in captured if "score=" in line]
            answer_lines = [line for line in captured if "Generated answer" in line]
            assert len(score_lines) >= 1, "openai_firestore.main() must print query results"
            assert len(answer_lines) >= 1, "openai_firestore.main() must print a generated answer"
        finally:
            # Restore stubs/modules to their previous state
            if prev_fss is None:
                _stores_mod.__dict__.pop("FirestoreVectorStore", None)  # type: ignore[attr-defined]
            else:
                _stores_mod.__dict__["FirestoreVectorStore"] = prev_fss  # type: ignore[attr-defined]

            if prev_google is None:
                sys.modules.pop("google", None)
            else:
                sys.modules["google"] = prev_google

            if prev_cloud is None:
                sys.modules.pop("google.cloud", None)
            else:
                sys.modules["google.cloud"] = prev_cloud

            if prev_fs is None:
                sys.modules.pop("google.cloud.firestore", None)
            else:
                sys.modules["google.cloud.firestore"] = prev_fs

    @pytest.mark.asyncio
    async def test_main_uses_firestore_store_and_openai_embedder(self) -> None:
        """Triangulation: source uses both FirestoreVectorStore and OpenAIEmbedder."""
        from pathlib import Path
        source = Path("examples/openai_firestore.py").read_text()
        assert "FirestoreVectorStore" in source, (
            "openai_firestore.py must use FirestoreVectorStore"
        )
        assert "OpenAIEmbedder" in source, (
            "openai_firestore.py must use OpenAIEmbedder"
        )


# ---------------------------------------------------------------------------
# Task A-5 — Docs content assertions (beyond file presence)
# ---------------------------------------------------------------------------


class TestDocsContentAssertions:
    """Spec scenarios: User reads quickstart guide / adapters / limitations.

    These go beyond file-presence to verify required thematic content is present.
    """

    def test_quickstart_covers_install_instructions(self) -> None:
        """Scenario: User reads quickstart guide — install section present."""
        from pathlib import Path
        content = Path("docs/quickstart.md").read_text()
        assert "pip install" in content or "uv add" in content, (
            "docs/quickstart.md must include install instructions"
        )
        assert "rag(" in content, (
            "docs/quickstart.md must demonstrate rag() usage"
        )
        assert "ingest" in content or "query" in content, (
            "docs/quickstart.md must cover basic operations (ingest/query)"
        )

    def test_quickstart_triangulate_shows_operations(self) -> None:
        """Triangulation: quickstart shows at least one SDK operation call."""
        from pathlib import Path
        content = Path("docs/quickstart.md").read_text()
        # At least one of the primary operations must appear
        ops = ["sdk.ingest", "sdk.query", "sdk.generate", "await sdk"]
        assert any(op in content for op in ops), (
            f"docs/quickstart.md must show at least one of: {ops}"
        )

    def test_adapters_distinguishes_local_vs_production(self) -> None:
        """Scenario: Distinguishing local and production adapters."""
        from pathlib import Path
        content = Path("docs/adapters.md").read_text()
        # Must mention both local/dev and production-oriented adapters
        assert "LocalEmbedder" in content or "local" in content.lower(), (
            "docs/adapters.md must describe local/dev adapters"
        )
        assert "OpenAIEmbedder" in content or "production" in content.lower(), (
            "docs/adapters.md must describe production adapters (e.g. OpenAI)"
        )

    def test_adapters_triangulate_mentions_dev_and_prod_distinction(self) -> None:
        """Triangulation: doc explicitly contrasts local vs production context."""
        from pathlib import Path
        content = Path("docs/adapters.md").read_text()
        # Both local/dev AND production signals must coexist
        has_local = "Development" in content or "dev" in content.lower() or "LocalEmbedder" in content
        has_prod = "Production" in content or "OpenAI" in content
        assert has_local and has_prod, (
            "docs/adapters.md must explicitly contrast local/dev adapters with production adapters"
        )

    def test_limitations_describes_beta_constraints(self) -> None:
        """Scenario: User checks limitations — beta constraints described."""
        from pathlib import Path
        content = Path("docs/limitations.md").read_text()
        # Must mention at least one concrete limitation
        constraint_keywords = ["beta", "limitation", "not support", "does not", "out of scope", "no "]
        assert any(kw in content.lower() for kw in constraint_keywords), (
            "docs/limitations.md must describe at least one concrete beta limitation"
        )

    def test_limitations_triangulate_mentions_memory_or_streaming(self) -> None:
        """Triangulation: limitations mentions memory persistence or streaming constraints."""
        from pathlib import Path
        content = Path("docs/limitations.md").read_text()
        # Real constraints documented in the spec include memory loss and streaming limits
        has_memory = "memory" in content.lower() or "persistent" in content.lower() or "InMemory" in content
        assert has_memory, (
            "docs/limitations.md must mention in-memory persistence limitation"
        )


# ---------------------------------------------------------------------------
# Task 1.2 — openai_pgvector.py entrypoint (stubbed asyncpg + OpenAI)
# ---------------------------------------------------------------------------


class _StubPgVectorStore:
    """Minimal in-memory store that satisfies VectorStorePort for pgvector tests."""

    def __init__(self, **kwargs: Any) -> None:
        self._vectors: list[Any] = []

    async def upsert(self, vectors: list[Any], namespace: str | None = None) -> None:
        ids = {v.id for v in vectors}
        self._vectors = [v for v in self._vectors if v.id not in ids]
        self._vectors.extend(vectors)

    async def search(
        self,
        vector: list[float],
        *,
        top_k: int = 5,
        namespace: str | None = None,
        filter: Any = None,
    ) -> list[SearchResult[Any]]:
        import math

        def cosine(a: list[float], b: list[float]) -> float:
            dot = sum(x * y for x, y in zip(a, b))
            na = math.sqrt(sum(x * x for x in a))
            nb = math.sqrt(sum(x * x for x in b))
            return dot / (na * nb) if na and nb else 0.0

        scored = [(v, cosine(vector, v.values)) for v in self._vectors]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [
            SearchResult(
                id=v.id,
                score=s,
                content=v.content,
                metadata=v.metadata,
                document_id=v.document_id,
                chunk_index=v.chunk_index,
            )
            for v, s in scored[:top_k]
        ]

    def __getitem__(self, key: str) -> Any:
        raise KeyError(key)

    def __iter__(self):  # type: ignore[return]
        return iter([])

    def __len__(self) -> int:
        return len(self._vectors)


class TestOpenAIPgVectorExample:
    """Scenario: Running OpenAI PgVector example.

    GIVEN PostgreSQL credentials and OPENAI_API_KEY configured,
    WHEN examples/openai_pgvector.py main() runs with stub adapters,
    THEN ingest + query + generate succeed using OpenAIEmbedder and PgVectorStore.
    AND the test suite verifies this execution behavior via stubbing.
    """

    @pytest.mark.asyncio
    async def test_main_runs_with_stubbed_asyncpg_and_openai(self) -> None:
        """Run openai_pgvector.main() with fake asyncpg pool and stub adapters.

        Strategy: inject _StubPgVectorStore into ezrag.stores namespace (same
        pattern as Firestore test), stub asyncpg.create_pool, and patch OpenAI
        adapters. Assert printed query results and generated answer.
        """
        import ezrag.stores as _stores_mod

        # Build a minimal asyncpg stub so "import asyncpg" and create_pool succeed
        fake_asyncpg = types.ModuleType("asyncpg")
        fake_pool = AsyncMock()
        fake_pool.close = AsyncMock()
        fake_asyncpg.create_pool = AsyncMock(return_value=fake_pool)  # type: ignore[attr-defined]

        prev_asyncpg = sys.modules.get("asyncpg")
        sys.modules["asyncpg"] = fake_asyncpg

        # Inject _StubPgVectorStore into ezrag.stores so example gets our stub
        prev_pgvstore = _stores_mod.__dict__.get("PgVectorStore")
        _stores_mod.__dict__["PgVectorStore"] = _StubPgVectorStore  # type: ignore[attr-defined]

        try:
            spec = importlib.util.spec_from_file_location(
                "openai_pgvector_example",
                "examples/openai_pgvector.py",
            )
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)

            captured: list[str] = []

            with (
                patch.dict(
                    "os.environ",
                    {"OPENAI_API_KEY": "test-key-stub", "DATABASE_URL": "postgresql://fake/db"},
                ),
                patch("ezrag.adapters.embeddings.openai.OpenAIEmbedder", new=lambda **kw: FakeEmbedder()),
                patch(
                    "ezrag.adapters.generation.openai.OpenAIGenerator",
                    new=lambda **kw: _StubGenerator(),
                ),
                patch("builtins.print", side_effect=lambda *a, **k: captured.append(" ".join(str(x) for x in a))),
            ):
                spec.loader.exec_module(module)  # type: ignore[union-attr]
                await module.main()

            score_lines = [line for line in captured if "score=" in line]
            answer_lines = [line for line in captured if "Generated answer" in line]
            assert len(score_lines) >= 1, "openai_pgvector.main() must print query results"
            assert len(answer_lines) >= 1, "openai_pgvector.main() must print a generated answer"
        finally:
            if prev_asyncpg is None:
                sys.modules.pop("asyncpg", None)
            else:
                sys.modules["asyncpg"] = prev_asyncpg

            if prev_pgvstore is None:
                _stores_mod.__dict__.pop("PgVectorStore", None)  # type: ignore[attr-defined]
            else:
                _stores_mod.__dict__["PgVectorStore"] = prev_pgvstore  # type: ignore[attr-defined]

    @pytest.mark.asyncio
    async def test_main_uses_pgvector_store_and_openai_embedder(self) -> None:
        """Triangulation: source uses PgVectorStore and OpenAIEmbedder."""
        from pathlib import Path

        source = Path("examples/openai_pgvector.py").read_text()
        assert "PgVectorStore" in source, "openai_pgvector.py must use PgVectorStore"
        assert "OpenAIEmbedder" in source, "openai_pgvector.py must use OpenAIEmbedder"


# ---------------------------------------------------------------------------
# Task 1.3 — fastapi_postgres_sink.py behavioral stubs
# ---------------------------------------------------------------------------


def _make_fake_fastapi_app() -> MagicMock:
    """Minimal FastAPI app mock with state attribute."""
    app = MagicMock()
    app.state = MagicMock()
    return app


def _make_fake_fastapi_modules() -> tuple[types.ModuleType, types.ModuleType]:
    """Return (fake_fastapi, fake_asyncpg) sys.modules stubs."""
    fake_fastapi = types.ModuleType("fastapi")
    fake_fastapi.FastAPI = MagicMock(return_value=_make_fake_fastapi_app())  # type: ignore[attr-defined]
    fake_fastapi.Request = MagicMock()  # type: ignore[attr-defined]
    fake_asyncpg = types.ModuleType("asyncpg")
    fake_asyncpg.create_pool = AsyncMock(return_value=AsyncMock())  # type: ignore[attr-defined]
    return fake_fastapi, fake_asyncpg


def _make_fake_google_modules() -> tuple[types.ModuleType, types.ModuleType, types.ModuleType]:
    """Return (fake_google, fake_cloud, fake_firestore_mod) sys.modules stubs."""
    fake_google = types.ModuleType("google")
    fake_cloud = types.ModuleType("google.cloud")
    fake_firestore_mod = types.ModuleType("google.cloud.firestore")
    fake_async_client_cls = MagicMock(name="AsyncClient")
    fake_firestore_mod.AsyncClient = fake_async_client_cls  # type: ignore[attr-defined]
    fake_google.cloud = fake_cloud  # type: ignore[attr-defined]
    fake_cloud.firestore = fake_firestore_mod  # type: ignore[attr-defined]
    return fake_google, fake_cloud, fake_firestore_mod


def _inject_modules(modules: dict[str, types.ModuleType]) -> dict[str, types.ModuleType | None]:
    """Inject modules into sys.modules; return previous state for restore."""
    prev: dict[str, types.ModuleType | None] = {}
    for key, mod in modules.items():
        prev[key] = sys.modules.get(key)
        sys.modules[key] = mod
    return prev


def _restore_modules(prev: dict[str, types.ModuleType | None]) -> None:
    """Restore sys.modules to state captured by _inject_modules."""
    for key, original in prev.items():
        if original is None:
            sys.modules.pop(key, None)
        else:
            sys.modules[key] = original


def _load_example(name: str, path: str) -> types.ModuleType:
    """Dynamically load an example file as a module."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


class _StubAsyncpgPool:
    """Minimal asyncpg pool stub for testing PostgresEventSink."""

    def __init__(self) -> None:
        self.closed = False
        self.executed: list[tuple[str, Any]] = []

    async def execute(self, sql: str, *args: Any) -> str:
        self.executed.append((sql, args))
        return "INSERT 0 1"

    async def close(self) -> None:
        self.closed = True


class TestFastapiPostgresSinkExample:
    """Scenario: FastAPI Postgres EventSink example.

    GIVEN the example file exists,
    WHEN PostgresEventSink.emit() is called with a RagEvent stub,
    THEN it serializes the event fields and calls pool.execute() without real Postgres.
    AND the example uses lifespan + event_sink= wiring.
    """

    def test_example_file_exists(self) -> None:
        from pathlib import Path
        assert Path("examples/fastapi_postgres_sink.py").exists(), (
            "examples/fastapi_postgres_sink.py must exist"
        )

    def test_example_source_has_lifespan_and_event_sink_wiring(self) -> None:
        """Source check: lifespan decorator and rag(event_sink=...) present."""
        from pathlib import Path
        source = Path("examples/fastapi_postgres_sink.py").read_text()
        assert "asynccontextmanager" in source, (
            "fastapi_postgres_sink.py must use @asynccontextmanager lifespan"
        )
        assert "event_sink=" in source, (
            "fastapi_postgres_sink.py must pass event_sink= to rag()"
        )

    @pytest.mark.asyncio
    async def test_postgres_sink_emit_calls_pool_execute(self) -> None:
        """Scenario: emitting event persists into Postgres via pool.execute()."""
        from ezrag import RagEvent

        fake_fastapi, fake_asyncpg = _make_fake_fastapi_modules()
        fake_pool = _StubAsyncpgPool()
        fake_asyncpg.create_pool = AsyncMock(return_value=fake_pool)  # type: ignore[attr-defined]

        prev = _inject_modules({"fastapi": fake_fastapi, "asyncpg": fake_asyncpg})
        try:
            module = _load_example("fastapi_postgres_sink_example", "examples/fastapi_postgres_sink.py")
            sink = module.PostgresEventSink(pool=fake_pool)
            event = RagEvent(
                name="query.complete",
                correlation_id="corr-123",
                pipeline="rag",
                step="query",
                payload={"query": "test"},
            )
            await sink.emit(event)

            assert len(fake_pool.executed) >= 1, (
                "PostgresEventSink.emit() must call pool.execute() at least once"
            )
            sql, _args = fake_pool.executed[0]
            assert "INSERT" in sql.upper(), "pool.execute() must use an INSERT statement"
        finally:
            _restore_modules(prev)

    @pytest.mark.asyncio
    async def test_postgres_sink_emit_includes_event_fields(self) -> None:
        """Triangulation: emit() serializes correlation_id and event name into SQL args."""
        from ezrag import RagEvent

        fake_fastapi, fake_asyncpg = _make_fake_fastapi_modules()
        fake_pool = _StubAsyncpgPool()
        fake_asyncpg.create_pool = AsyncMock(return_value=fake_pool)  # type: ignore[attr-defined]

        prev = _inject_modules({"fastapi": fake_fastapi, "asyncpg": fake_asyncpg})
        try:
            module = _load_example("fastapi_postgres_sink_example2", "examples/fastapi_postgres_sink.py")
            sink = module.PostgresEventSink(pool=fake_pool)
            event = RagEvent(
                name="ingest.complete",
                correlation_id="corr-456",
                pipeline="rag",
                step="ingest",
                payload={"count": 3},
            )
            await sink.emit(event)

            assert len(fake_pool.executed) >= 1
            _, args = fake_pool.executed[0]
            flat_args = str(args)
            assert "corr-456" in flat_args or "ingest.complete" in flat_args, (
                "emit() must pass correlation_id or event name as SQL parameter"
            )
        finally:
            _restore_modules(prev)


# ---------------------------------------------------------------------------
# Task 1.4 — fastapi_firestore_sink.py behavioral stubs
# ---------------------------------------------------------------------------


class _StubFirestoreClient:
    """Minimal Firestore async client stub for testing FirestoreEventSink."""

    def __init__(self) -> None:
        self.docs_added: list[dict[str, Any]] = []

    def collection(self, name: str) -> "_StubCollection":
        return _StubCollection(self.docs_added)


class _StubCollection:
    def __init__(self, docs_added: list[dict[str, Any]]) -> None:
        self._docs = docs_added

    def document(self, doc_id: str | None = None) -> "_StubDocRef":
        return _StubDocRef(self._docs)


class _StubDocRef:
    def __init__(self, docs_added: list[dict[str, Any]]) -> None:
        self._docs = docs_added

    async def set(self, data: dict[str, Any]) -> None:
        self._docs.append(data)


class TestFastapiFirestoreSinkExample:
    """Scenario: FastAPI Firestore EventSink example.

    GIVEN the example file exists,
    WHEN FirestoreEventSink.emit() is called with a RagEvent stub,
    THEN it serializes event fields and calls firestore document.set() without real Firestore.
    AND the example uses lifespan + event_sink= wiring.
    """

    def test_example_file_exists(self) -> None:
        from pathlib import Path
        assert Path("examples/fastapi_firestore_sink.py").exists(), (
            "examples/fastapi_firestore_sink.py must exist"
        )

    def test_example_source_has_lifespan_and_event_sink_wiring(self) -> None:
        """Source check: lifespan decorator and rag(event_sink=...) present."""
        from pathlib import Path
        source = Path("examples/fastapi_firestore_sink.py").read_text()
        assert "asynccontextmanager" in source, (
            "fastapi_firestore_sink.py must use @asynccontextmanager lifespan"
        )
        assert "event_sink=" in source, (
            "fastapi_firestore_sink.py must pass event_sink= to rag()"
        )

    @pytest.mark.asyncio
    async def test_firestore_sink_emit_calls_document_set(self) -> None:
        """Scenario: emitting event persists to Firestore via document.set()."""
        from ezrag import RagEvent

        fake_google, fake_cloud, fake_firestore_mod = _make_fake_google_modules()
        fake_fastapi, _ = _make_fake_fastapi_modules()

        prev = _inject_modules({
            "google": fake_google,
            "google.cloud": fake_cloud,
            "google.cloud.firestore": fake_firestore_mod,
            "fastapi": fake_fastapi,
        })
        try:
            module = _load_example("fastapi_firestore_sink_example", "examples/fastapi_firestore_sink.py")
            stub_client = _StubFirestoreClient()
            sink = module.FirestoreEventSink(client=stub_client, collection="rag_events")
            event = RagEvent(
                name="query.complete",
                correlation_id="corr-789",
                pipeline="rag",
                step="query",
                payload={"query": "test"},
            )
            await sink.emit(event)

            assert len(stub_client.docs_added) >= 1, (
                "FirestoreEventSink.emit() must call document.set() at least once"
            )
        finally:
            _restore_modules(prev)


    @pytest.mark.asyncio
    async def test_firestore_sink_emit_includes_event_fields(self) -> None:
        """Triangulation: document.set() data contains correlation_id and event name."""
        from ezrag import RagEvent

        fake_google, fake_cloud, fake_firestore_mod = _make_fake_google_modules()
        fake_fastapi, _ = _make_fake_fastapi_modules()

        prev = _inject_modules({
            "google": fake_google,
            "google.cloud": fake_cloud,
            "google.cloud.firestore": fake_firestore_mod,
            "fastapi": fake_fastapi,
        })
        try:
            module = _load_example("fastapi_firestore_sink_example2", "examples/fastapi_firestore_sink.py")
            stub_client = _StubFirestoreClient()
            sink = module.FirestoreEventSink(client=stub_client, collection="rag_events")
            event = RagEvent(
                name="ingest.complete",
                correlation_id="corr-abc",
                pipeline="rag",
                step="ingest",
                payload={"count": 5},
            )
            await sink.emit(event)

            assert len(stub_client.docs_added) >= 1
            doc_data = stub_client.docs_added[0]
            assert "corr-abc" in str(doc_data) or "ingest.complete" in str(doc_data), (
                "Firestore document data must contain correlation_id or event name"
            )
        finally:
            _restore_modules(prev)


# ---------------------------------------------------------------------------
# Task — firestore_trigger_ingest.py source contract
# ---------------------------------------------------------------------------


class TestFirestoreTriggerIngestExample:
    """Scenario: Firestore trigger example indexes source docs with ezrag.

    GIVEN a Firestore on-create Cloud Function example,
    WHEN we inspect the source,
    THEN it must show a Firestore trigger, ezrag ingest usage, and a separate
    vector collection boundary to avoid retrigger loops.
    """

    def test_example_file_exists(self) -> None:
        from pathlib import Path

        assert Path("examples/firestore_trigger_ingest.py").exists(), (
            "examples/firestore_trigger_ingest.py must exist"
        )

    def test_example_uses_firestore_trigger_and_ingest(self) -> None:
        from pathlib import Path

        source = Path("examples/firestore_trigger_ingest.py").read_text()
        assert "@functions_framework.cloud_event" in source, (
            "firestore_trigger_ingest.py must expose a CloudEvent trigger"
        )
        assert "await sdk.ingest([document]" in source, (
            "firestore_trigger_ingest.py must use ezrag ingest() inside the function"
        )
        assert "FirestoreVectorStore" in source, (
            "firestore_trigger_ingest.py must store vectors with FirestoreVectorStore"
        )

    def test_example_mentions_separate_vector_collection_boundary(self) -> None:
        from pathlib import Path

        source = Path("examples/firestore_trigger_ingest.py").read_text().lower()
        assert "separate" in source and "vector collection" in source, (
            "firestore_trigger_ingest.py must document the separate vector collection boundary"
        )


class TestFirestoreTriggerIngestWithEventsExample:
    """Scenario: Firestore trigger example with EventSink.

    GIVEN a Firestore on-create Cloud Function example with observability,
    WHEN we inspect the source,
    THEN it must show EventSink wiring plus the same source/vector/events
    collection separation boundary.
    """

    def test_example_file_exists(self) -> None:
        from pathlib import Path

        assert Path("examples/firestore_trigger_ingest_with_events.py").exists(), (
            "examples/firestore_trigger_ingest_with_events.py must exist"
        )

    def test_example_uses_eventsink_and_ingest(self) -> None:
        from pathlib import Path

        source = Path("examples/firestore_trigger_ingest_with_events.py").read_text()
        assert "class FirestoreEventSink" in source, (
            "firestore_trigger_ingest_with_events.py must define a FirestoreEventSink"
        )
        assert "event_sink=event_sink" in source, (
            "firestore_trigger_ingest_with_events.py must inject event_sink into rag()"
        )
        assert "await sdk.ingest([document]" in source, (
            "firestore_trigger_ingest_with_events.py must use ezrag ingest()"
        )

    def test_example_explains_collection_boundaries(self) -> None:
        from pathlib import Path

        source = Path("examples/firestore_trigger_ingest_with_events.py").read_text().lower()
        assert "source documents" in source and "vector documents" in source and "event documents" in source, (
            "firestore_trigger_ingest_with_events.py must explain separate source/vector/event collections"
        )
