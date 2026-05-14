"""Tests for public-api-surface: rag factory, alias namespaces, optional deps, backward compat."""
from __future__ import annotations

import importlib


# ---------------------------------------------------------------------------
# Task 1.1 — rag(...) factory returns RAGClient, keyword parity
# ---------------------------------------------------------------------------


def test_rag_factory_exists() -> None:
    import ezrag

    assert hasattr(ezrag, "rag"), "ezrag.rag must exist"


def test_rag_factory_returns_ragclient_with_no_args() -> None:
    import ezrag

    client = ezrag.rag()
    assert isinstance(client, ezrag.RAGClient)


def test_rag_factory_forwards_embedder() -> None:
    from ezrag import rag, RAGClient
    from ezrag.adapters.embeddings.fake import FakeEmbedder

    embedder = FakeEmbedder()
    client = rag(embedder=embedder)
    assert isinstance(client, RAGClient)


def test_rag_factory_keyword_only_signature() -> None:
    """rag(...) must reject positional args — all params must be keyword-only."""
    import inspect
    from ezrag.facade import rag

    sig = inspect.signature(rag)
    for name, param in sig.parameters.items():
        assert param.kind == inspect.Parameter.KEYWORD_ONLY, (
            f"Parameter '{name}' must be keyword-only"
        )


def test_rag_factory_has_same_params_as_ragclient_init() -> None:
    import inspect
    from ezrag.facade import rag, RAGClient

    rag_params = set(inspect.signature(rag).parameters)
    ragclient_params = {
        k
        for k, v in inspect.signature(RAGClient.__init__).parameters.items()
        if k != "self"
    }
    assert rag_params == ragclient_params, (
        f"rag() params {rag_params} must match RAGClient.__init__ params {ragclient_params}"
    )


# ---------------------------------------------------------------------------
# Task 1.2 — alias namespace identity checks
# ---------------------------------------------------------------------------


def test_ezrag_embeddings_fakeembedder_is_same_class() -> None:
    from ezrag.embeddings import FakeEmbedder as AliasClass
    from ezrag.adapters.embeddings.fake import FakeEmbedder as DeepClass

    assert AliasClass is DeepClass


def test_ezrag_embeddings_ollamaembedder_is_same_class() -> None:
    from ezrag.embeddings import OllamaEmbedder as AliasClass
    from ezrag.adapters.embeddings.ollama import OllamaEmbedder as DeepClass

    assert AliasClass is DeepClass


def test_ezrag_stores_inmemoryvectorstore_is_same_class() -> None:
    from ezrag.stores import InMemoryVectorStore as AliasClass
    from ezrag.adapters.stores.memory import InMemoryVectorStore as DeepClass

    assert AliasClass is DeepClass


def test_ezrag_generators_ollamagenerator_is_same_class() -> None:
    from ezrag.generators import OllamaGenerator as AliasClass
    from ezrag.adapters.generation.ollama import OllamaGenerator as DeepClass

    assert AliasClass is DeepClass


def test_ezrag_chunkers_markdownchunker_is_same_class() -> None:
    from ezrag.chunkers import MarkdownChunker as AliasClass
    from ezrag.adapters.chunking.markdown import MarkdownChunker as DeepClass

    assert AliasClass is DeepClass


def test_ezrag_chunkers_all_four_chunkers_accessible() -> None:
    """All four chunkers must resolve to their canonical deep-import counterparts."""
    from ezrag.chunkers import (
        MarkdownChunker,
        PassthroughChunker,
        RecursiveChunker,
        SemanticChunker,
    )
    from ezrag.adapters.chunking.markdown import MarkdownChunker as DeepMarkdown
    from ezrag.adapters.chunking.passthrough import PassthroughChunker as DeepPassthrough
    from ezrag.adapters.chunking.recursive import RecursiveChunker as DeepRecursive
    from ezrag.adapters.chunking.semantic import SemanticChunker as DeepSemantic

    assert MarkdownChunker is DeepMarkdown
    assert PassthroughChunker is DeepPassthrough
    assert RecursiveChunker is DeepRecursive
    assert SemanticChunker is DeepSemantic


# ---------------------------------------------------------------------------
# Task 1.3 — optional-dependency safety: namespace import never fails
# ---------------------------------------------------------------------------


def test_import_ezrag_embeddings_module_does_not_raise() -> None:
    """ezrag.embeddings must expose at least FakeEmbedder and LocalEmbedder in __all__."""
    mod = importlib.import_module("ezrag.embeddings")
    assert "FakeEmbedder" in mod.__all__
    assert "LocalEmbedder" in mod.__all__


def test_import_ezrag_stores_module_does_not_raise() -> None:
    """ezrag.stores must expose InMemoryVectorStore in __all__."""
    mod = importlib.import_module("ezrag.stores")
    assert "InMemoryVectorStore" in mod.__all__


def test_import_ezrag_generators_module_does_not_raise() -> None:
    """ezrag.generators must expose OllamaGenerator in __all__."""
    mod = importlib.import_module("ezrag.generators")
    assert "OllamaGenerator" in mod.__all__


def test_ezrag_embeddings_unknown_name_raises_attribute_error() -> None:
    import ezrag.embeddings as emb
    import pytest

    with pytest.raises(AttributeError):
        _ = emb.NonExistentEmbedder  # type: ignore[attr-defined]


def test_ezrag_stores_unknown_name_raises_attribute_error() -> None:
    import ezrag.stores as stores
    import pytest

    with pytest.raises(AttributeError):
        _ = stores.NonExistentStore  # type: ignore[attr-defined]


def test_ezrag_generators_unknown_name_raises_attribute_error() -> None:
    import ezrag.generators as gens
    import pytest

    with pytest.raises(AttributeError):
        _ = gens.NonExistentGenerator  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Task 1.4 — MissingDependencyError inherits ImportError
# ---------------------------------------------------------------------------


def test_missing_dependency_error_is_import_error() -> None:
    from ezrag.core.errors import MissingDependencyError

    err = MissingDependencyError("openai")
    assert isinstance(err, ImportError), "MissingDependencyError must be an ImportError"


# ---------------------------------------------------------------------------
# Task 1.3 (triangulation) — optional-dependency missing: access raises ImportError
# ---------------------------------------------------------------------------


def test_openai_embedder_raises_missing_dependency_when_openai_absent() -> None:
    """Instantiating OpenAIEmbedder without a client raises MissingDependencyError
    (which IS an ImportError) when the ``openai`` package is not available."""
    import sys
    import unittest.mock as mock

    import pytest

    from ezrag.core.errors import MissingDependencyError

    # Temporarily hide the 'openai' package so the lazy import inside __init__ fails
    with mock.patch.dict(sys.modules, {"openai": None}):
        from ezrag.adapters.embeddings.openai import OpenAIEmbedder

        with pytest.raises(MissingDependencyError):
            OpenAIEmbedder()


def test_openai_generator_raises_missing_dependency_when_openai_absent() -> None:
    """Instantiating OpenAIGenerator without a client raises MissingDependencyError
    when the ``openai`` package is not available."""
    import sys
    import unittest.mock as mock

    import pytest

    from ezrag.core.errors import MissingDependencyError

    with mock.patch.dict(sys.modules, {"openai": None}):
        from ezrag.adapters.generation.openai import OpenAIGenerator

        with pytest.raises(MissingDependencyError):
            OpenAIGenerator()


# ---------------------------------------------------------------------------
# beta-api-stabilization — Phase 1: RED tests
# ---------------------------------------------------------------------------

# Task 1.1 — LocalEmbedder canonical name, identity, and behavioral checks


def test_local_embedder_importable_from_ezrag_embeddings() -> None:
    """LocalEmbedder must be in ezrag.embeddings.__all__ (behavioral contract check)."""
    import ezrag.embeddings as emb
    assert "LocalEmbedder" in emb.__all__, "LocalEmbedder must be listed in ezrag.embeddings.__all__"


def test_local_embedder_is_fake_embedder() -> None:
    from ezrag.embeddings import LocalEmbedder
    from ezrag.adapters.embeddings.fake import FakeEmbedder

    assert LocalEmbedder is FakeEmbedder


def test_local_embedder_embed_query_returns_nonempty_float_vector() -> None:
    import asyncio
    from ezrag.embeddings import LocalEmbedder

    result = asyncio.run(LocalEmbedder().embed_query("hello"))
    assert isinstance(result, list) and len(result) > 0
    assert all(isinstance(v, float) for v in result)


def test_local_embedder_embed_documents_returns_correct_batch_length() -> None:
    import asyncio
    from ezrag.embeddings import LocalEmbedder

    texts = ["foo", "bar", "baz"]
    result = asyncio.run(LocalEmbedder().embed_documents(texts))
    assert len(result) == 3
    assert all(len(vec) > 0 for vec in result)


def test_local_embedder_embed_query_is_deterministic() -> None:
    import asyncio
    import math
    from ezrag.embeddings import LocalEmbedder

    embedder = LocalEmbedder()
    v1 = asyncio.run(embedder.embed_query("deterministic"))
    v2 = asyncio.run(embedder.embed_query("deterministic"))
    assert len(v1) == len(v2)
    for a, b in zip(v1, v2):
        assert (math.isnan(a) and math.isnan(b)) or a == b


# Task 1.2 — Namespace behavioral checks and __all__ contract


def test_ezrag_embeddings_all_contains_local_embedder() -> None:
    import ezrag.embeddings as emb

    assert "LocalEmbedder" in emb.__all__


def test_ezrag_embeddings_all_does_not_expose_unknown_names() -> None:
    import ezrag.embeddings as emb

    for name in emb.__all__:
        # Every name in __all__ must resolve to a non-None, importable class/object
        obj = getattr(emb, name)
        assert obj is not None, f"__all__ entry '{name}' resolved to None"
        assert isinstance(obj, type), (
            f"__all__ entry '{name}' must be a class (got {type(obj).__name__})"
        )


def test_ezrag_embeddings_unknown_name_raises_attribute_error_triangulation() -> None:
    """Second data point: a different unknown name also raises AttributeError."""
    import pytest
    import ezrag.embeddings as emb

    with pytest.raises(AttributeError):
        _ = emb.AnotherNonExistentClass  # type: ignore[attr-defined]


def test_ezrag_rerankers_import_does_not_raise() -> None:
    """ezrag.rerankers must import cleanly and expose __all__."""
    import importlib
    mod = importlib.import_module("ezrag.rerankers")
    assert hasattr(mod, "__all__")
    assert isinstance(mod.__all__, list)


def test_ezrag_rerankers_all_contains_three_rerankers() -> None:
    import ezrag.rerankers as rerankers

    assert "LocalReranker" in rerankers.__all__
    assert "CohereReranker" in rerankers.__all__
    assert "LLMReranker" in rerankers.__all__


def test_ezrag_rerankers_local_resolves_to_adapter() -> None:
    from ezrag.rerankers import LocalReranker as AliasClass
    from ezrag.adapters.reranking.local import LocalReranker as DeepClass

    assert AliasClass is DeepClass


def test_ezrag_rerankers_cohere_resolves_to_adapter() -> None:
    from ezrag.rerankers import CohereReranker as AliasClass
    from ezrag.adapters.reranking.cohere import CohereReranker as DeepClass

    assert AliasClass is DeepClass


def test_ezrag_rerankers_llm_resolves_to_adapter() -> None:
    from ezrag.rerankers import LLMReranker as AliasClass
    from ezrag.adapters.reranking.llm import LLMReranker as DeepClass

    assert AliasClass is DeepClass


def test_ezrag_rerankers_unknown_name_raises_attribute_error() -> None:
    import pytest
    import ezrag.rerankers as rerankers

    with pytest.raises(AttributeError):
        _ = rerankers.NonExistentReranker  # type: ignore[attr-defined]


def test_import_ezrag_rerankers_does_not_import_cohere() -> None:
    """Importing ezrag.rerankers must NOT eagerly import cohere (lazy guard)."""
    import sys
    import importlib
    import unittest.mock as mock

    with mock.patch.dict(sys.modules, {"cohere": None}):
        mod = importlib.import_module("ezrag.rerankers")
        assert "LocalReranker" in mod.__all__
        assert "CohereReranker" in mod.__all__
        assert "LLMReranker" in mod.__all__


# Task 1.3 — rag() still returns RAGClient; default embedder is LocalEmbedder-compatible


def test_rag_returns_ragclient_type() -> None:
    from ezrag import rag, RAGClient

    client = rag()
    assert isinstance(client, RAGClient)


def test_facade_default_embedder_is_local_embedder() -> None:
    """RAGClient default embedder MUST be a LocalEmbedder instance (contract/behavior check)."""
    import asyncio
    from ezrag.facade import RAGClient
    from ezrag.embeddings import LocalEmbedder

    client = RAGClient()
    # Exercise the default embedder by running an actual embed_query call through the client's
    # internal embedder, which surfaces whether LocalEmbedder is wired as the default.
    # We access _ingest to reach the embedder without adding a public accessor.
    default_embedder = client._ingest._embedder  # type: ignore[attr-defined]
    assert isinstance(default_embedder, LocalEmbedder), (
        f"Default embedder must be LocalEmbedder, got {type(default_embedder).__name__}"
    )
    # Behavioral contract: the default embedder must produce non-empty float vectors
    result = asyncio.run(default_embedder.embed_query("ezrag default"))
    assert isinstance(result, list) and len(result) > 0
    assert all(isinstance(v, float) for v in result)


# ---------------------------------------------------------------------------
# original test (was last before our additions)
# ---------------------------------------------------------------------------


def test_firestore_vector_store_module_imports_cleanly_when_google_absent() -> None:
    """ezrag.adapters.stores.firestore must import cleanly even when google-cloud-firestore is absent.

    After beta-optional-deps-hardening: FirestoreVectorStore uses lazy constructor imports,
    so the module itself must be importable even when Google deps are masked.
    Failure moves to instantiation time.
    """
    import sys
    import importlib
    import unittest.mock as mock

    # Mask all google.cloud.firestore-related modules to simulate the package being absent
    google_mods = {
        k: None
        for k in list(sys.modules)
        if k.startswith("google.cloud.firestore") or k == "google.cloud.firestore"
    }
    google_mods.update({
        "google.cloud.firestore": None,
        "google.cloud.firestore_v1": None,
        "google.cloud.firestore_v1.vector": None,
        "google.cloud.firestore_v1.base_vector_query": None,
        "google.cloud": None,
    })

    firestore_mod_key = "ezrag.adapters.stores.firestore"
    original_mod = sys.modules.pop(firestore_mod_key, None)

    try:
        with mock.patch.dict(sys.modules, google_mods):
            # Module import must NOT raise — lazy design
            mod = importlib.import_module(firestore_mod_key)
            assert hasattr(mod, "FirestoreVectorStore"), "FirestoreVectorStore must be accessible"

        # Verify instantiation fails with MissingDependencyError
        from ezrag.core.errors import MissingDependencyError
        from unittest.mock import MagicMock

        # Re-unload to test under masked deps
        sys.modules.pop(firestore_mod_key, None)
        with mock.patch.dict(sys.modules, google_mods):
            mod2 = importlib.import_module(firestore_mod_key)
            import pytest
            with pytest.raises(MissingDependencyError, match="ezrag\\[firestore\\]"):
                mod2.FirestoreVectorStore(client=MagicMock())
    finally:
        if original_mod is not None:
            sys.modules[firestore_mod_key] = original_mod
        elif firestore_mod_key in sys.modules:
            del sys.modules[firestore_mod_key]


# ---------------------------------------------------------------------------
# beta-pgvector-store — Task 1.5: public API surface for pgvector extras
# ---------------------------------------------------------------------------


def test_missing_dependency_error_importable_from_ezrag() -> None:
    """from ezrag import MissingDependencyError MUST succeed (core-exports spec)."""
    from ezrag import MissingDependencyError  # noqa: F401 — import IS the assertion

    assert MissingDependencyError is not None


def test_missing_dependency_error_is_subclass_of_ezrag_error_and_import_error() -> None:
    """MissingDependencyError must be both an EzRAGError and an ImportError."""
    from ezrag import MissingDependencyError
    from ezrag.core.errors import EzRAGError

    assert issubclass(MissingDependencyError, EzRAGError)
    assert issubclass(MissingDependencyError, ImportError)


def test_missing_dependency_error_in_ezrag_all() -> None:
    """MissingDependencyError must appear in ezrag.__all__."""
    import ezrag

    assert "MissingDependencyError" in ezrag.__all__


def test_ezrag_stores_pgvectorstore_in_all() -> None:
    """PgVectorStore must be listed in ezrag.stores.__all__ (lazy — no eager import)."""
    import ezrag.stores as stores

    assert "PgVectorStore" in stores.__all__


def test_ezrag_adapters_stores_pgvectorstore_in_all() -> None:
    """PgVectorStore must be listed in ezrag.adapters.stores.__all__."""
    import ezrag.adapters.stores as adapter_stores

    assert "PgVectorStore" in adapter_stores.__all__


def test_ezrag_stores_pgvectorstore_lazy_resolves_to_adapter() -> None:
    """ezrag.stores.PgVectorStore must resolve to the canonical adapter class."""
    from ezrag.stores import PgVectorStore as AliasClass
    from ezrag.adapters.stores.pgvector import PgVectorStore as DeepClass

    assert AliasClass is DeepClass


def test_ezrag_adapters_stores_pgvectorstore_lazy_resolves_to_adapter() -> None:
    """ezrag.adapters.stores.PgVectorStore must resolve to the canonical adapter class."""
    from ezrag.adapters.stores import PgVectorStore as AliasClass
    from ezrag.adapters.stores.pgvector import PgVectorStore as DeepClass

    assert AliasClass is DeepClass


def test_import_ezrag_stores_does_not_import_asyncpg() -> None:
    """Importing ezrag.stores must NOT eagerly import asyncpg (lazy guard)."""
    import sys
    import importlib
    import unittest.mock as mock

    # Confirm that masking asyncpg does NOT break importing the namespace
    with mock.patch.dict(sys.modules, {"asyncpg": None, "pgvector": None}):
        # Re-import the namespace under the mask — must not raise
        mod = importlib.import_module("ezrag.stores")
        assert "PgVectorStore" in mod.__all__
