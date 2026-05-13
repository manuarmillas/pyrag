"""Tests for public-api-surface: rag factory, alias namespaces, optional deps, backward compat."""
from __future__ import annotations

import importlib


# ---------------------------------------------------------------------------
# Task 1.1 — rag(...) factory returns RAGClient, keyword parity
# ---------------------------------------------------------------------------


def test_rag_factory_exists() -> None:
    import pyrag

    assert hasattr(pyrag, "rag"), "pyrag.rag must exist"


def test_rag_factory_returns_ragclient_with_no_args() -> None:
    import pyrag

    client = pyrag.rag()
    assert isinstance(client, pyrag.RAGClient)


def test_rag_factory_forwards_embedder() -> None:
    from pyrag import rag, RAGClient
    from pyrag.adapters.embeddings.fake import FakeEmbedder

    embedder = FakeEmbedder()
    client = rag(embedder=embedder)
    assert isinstance(client, RAGClient)


def test_rag_factory_keyword_only_signature() -> None:
    """rag(...) must reject positional args — all params must be keyword-only."""
    import inspect
    from pyrag.facade import rag

    sig = inspect.signature(rag)
    for name, param in sig.parameters.items():
        assert param.kind == inspect.Parameter.KEYWORD_ONLY, (
            f"Parameter '{name}' must be keyword-only"
        )


def test_rag_factory_has_same_params_as_ragclient_init() -> None:
    import inspect
    from pyrag.facade import rag, RAGClient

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


def test_pyrag_embeddings_fakeembedder_is_same_class() -> None:
    from pyrag.embeddings import FakeEmbedder as AliasClass
    from pyrag.adapters.embeddings.fake import FakeEmbedder as DeepClass

    assert AliasClass is DeepClass


def test_pyrag_embeddings_ollamaembedder_is_same_class() -> None:
    from pyrag.embeddings import OllamaEmbedder as AliasClass
    from pyrag.adapters.embeddings.ollama import OllamaEmbedder as DeepClass

    assert AliasClass is DeepClass


def test_pyrag_stores_inmemoryvectorstore_is_same_class() -> None:
    from pyrag.stores import InMemoryVectorStore as AliasClass
    from pyrag.adapters.stores.memory import InMemoryVectorStore as DeepClass

    assert AliasClass is DeepClass


def test_pyrag_generators_ollamagenerator_is_same_class() -> None:
    from pyrag.generators import OllamaGenerator as AliasClass
    from pyrag.adapters.generation.ollama import OllamaGenerator as DeepClass

    assert AliasClass is DeepClass


def test_pyrag_chunkers_markdownchunker_is_same_class() -> None:
    from pyrag.chunkers import MarkdownChunker as AliasClass
    from pyrag.adapters.chunking.markdown import MarkdownChunker as DeepClass

    assert AliasClass is DeepClass


def test_pyrag_chunkers_all_four_chunkers_accessible() -> None:
    from pyrag.chunkers import (  # noqa: F401
        MarkdownChunker,
        PassthroughChunker,
        RecursiveChunker,
        SemanticChunker,
    )

    assert MarkdownChunker is not None
    assert PassthroughChunker is not None
    assert RecursiveChunker is not None
    assert SemanticChunker is not None


# ---------------------------------------------------------------------------
# Task 1.3 — optional-dependency safety: namespace import never fails
# ---------------------------------------------------------------------------


def test_import_pyrag_embeddings_module_does_not_raise() -> None:
    """Importing pyrag.embeddings must never raise ImportError."""
    mod = importlib.import_module("pyrag.embeddings")
    assert mod is not None


def test_import_pyrag_stores_module_does_not_raise() -> None:
    mod = importlib.import_module("pyrag.stores")
    assert mod is not None


def test_import_pyrag_generators_module_does_not_raise() -> None:
    mod = importlib.import_module("pyrag.generators")
    assert mod is not None


def test_pyrag_embeddings_unknown_name_raises_attribute_error() -> None:
    import pyrag.embeddings as emb
    import pytest

    with pytest.raises(AttributeError):
        _ = emb.NonExistentEmbedder  # type: ignore[attr-defined]


def test_pyrag_stores_unknown_name_raises_attribute_error() -> None:
    import pyrag.stores as stores
    import pytest

    with pytest.raises(AttributeError):
        _ = stores.NonExistentStore  # type: ignore[attr-defined]


def test_pyrag_generators_unknown_name_raises_attribute_error() -> None:
    import pyrag.generators as gens
    import pytest

    with pytest.raises(AttributeError):
        _ = gens.NonExistentGenerator  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Task 1.4 — MissingDependencyError inherits ImportError
# ---------------------------------------------------------------------------


def test_missing_dependency_error_is_import_error() -> None:
    from pyrag.core.errors import MissingDependencyError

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

    from pyrag.core.errors import MissingDependencyError

    # Temporarily hide the 'openai' package so the lazy import inside __init__ fails
    with mock.patch.dict(sys.modules, {"openai": None}):
        from pyrag.adapters.embeddings.openai import OpenAIEmbedder

        with pytest.raises(MissingDependencyError):
            OpenAIEmbedder()


def test_openai_generator_raises_missing_dependency_when_openai_absent() -> None:
    """Instantiating OpenAIGenerator without a client raises MissingDependencyError
    when the ``openai`` package is not available."""
    import sys
    import unittest.mock as mock

    import pytest

    from pyrag.core.errors import MissingDependencyError

    with mock.patch.dict(sys.modules, {"openai": None}):
        from pyrag.adapters.generation.openai import OpenAIGenerator

        with pytest.raises(MissingDependencyError):
            OpenAIGenerator()


def test_firestore_vector_store_module_raises_import_error_when_google_absent() -> None:
    """Importing FirestoreVectorStore when google-cloud-firestore is absent raises ImportError.

    FirestoreVectorStore uses eager module-level imports, so the ImportError surfaces
    at import time, not at instantiation time.  This verifies the documented
    optional-dependency error path for the Firestore adapter.
    """
    import sys
    import importlib
    import unittest.mock as mock

    import pytest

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

    # Also unload the adapter module so it re-imports under our patch
    firestore_mod_key = "pyrag.adapters.stores.firestore"
    original_mod = sys.modules.pop(firestore_mod_key, None)

    with mock.patch.dict(sys.modules, google_mods):
        with pytest.raises(ImportError):
            importlib.import_module(firestore_mod_key)

    # Restore original module so other tests aren't affected
    if original_mod is not None:
        sys.modules[firestore_mod_key] = original_mod
