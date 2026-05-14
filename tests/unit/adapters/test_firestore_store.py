"""Firestore adapter tests — strict TDD RED phase (tasks 1.3 / 3.x)."""
from __future__ import annotations

import sys
import importlib
from unittest.mock import AsyncMock, MagicMock

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_vector(id: str = "v1", values: list[float] | None = None, namespace: str | None = None,
                 metadata: dict | None = None):
    from ezrag.core.models import Vector

    return Vector(
        id=id,
        values=values or [1.0, 0.0, 0.0],
        content="content",
        metadata=metadata or {},
        document_id="doc1",
        chunk_index=0,
        namespace=namespace,
    )


def _make_store(client=None, collection: str = "vectors"):
    from ezrag.adapters.stores.firestore import FirestoreVectorStore

    if client is None:
        client = MagicMock()
    return FirestoreVectorStore(client=client, collection=collection)


# ---------------------------------------------------------------------------
# Task 1.3: Missing dependency guard (UPDATED — constructor-time, not import-time)
# ---------------------------------------------------------------------------

def test_firestore_module_imports_cleanly_when_google_deps_absent() -> None:
    """ezrag.adapters.stores.firestore must import without raising when google-cloud-firestore is masked."""
    mod_key = "ezrag.adapters.stores.firestore"
    original = sys.modules.pop(mod_key, None)
    google_mask = {
        "google.cloud.firestore": None,
        "google.cloud.firestore_v1": None,
        "google.cloud.firestore_v1.vector": None,
        "google.cloud.firestore_v1.base_vector_query": None,
        "google.cloud": None,
    }
    try:
        with pytest.MonkeyPatch().context() as mp:
            for k, v in google_mask.items():
                mp.setitem(sys.modules, k, v)
            # Import must NOT raise — lazy import design
            mod = importlib.import_module(mod_key)
            assert hasattr(mod, "FirestoreVectorStore")
    finally:
        if original is not None:
            sys.modules[mod_key] = original
        elif mod_key in sys.modules:
            del sys.modules[mod_key]


def test_firestore_store_raises_missing_dependency_error_on_instantiation_when_google_absent() -> None:
    """FirestoreVectorStore(...) must raise MissingDependencyError with ezrag[firestore] hint when google-cloud-firestore is absent."""
    from ezrag.core.errors import MissingDependencyError

    mod_key = "ezrag.adapters.stores.firestore"
    original = sys.modules.pop(mod_key, None)
    google_mask = {
        "google.cloud.firestore": None,
        "google.cloud.firestore_v1": None,
        "google.cloud.firestore_v1.vector": None,
        "google.cloud.firestore_v1.base_vector_query": None,
        "google.cloud": None,
    }
    try:
        with pytest.MonkeyPatch().context() as mp:
            for k, v in google_mask.items():
                mp.setitem(sys.modules, k, v)
            mod = importlib.import_module(mod_key)
            mock_client = MagicMock()
            with pytest.raises(MissingDependencyError, match="ezrag\\[firestore\\]"):
                mod.FirestoreVectorStore(client=mock_client)
    finally:
        if original is not None:
            sys.modules[mod_key] = original
        elif mod_key in sys.modules:
            del sys.modules[mod_key]


def test_firestore_store_missing_dependency_error_is_import_error() -> None:
    """MissingDependencyError raised by FirestoreVectorStore must also be an ImportError."""
    mod_key = "ezrag.adapters.stores.firestore"
    original = sys.modules.pop(mod_key, None)
    google_mask = {
        "google.cloud.firestore": None,
        "google.cloud.firestore_v1": None,
        "google.cloud.firestore_v1.vector": None,
        "google.cloud.firestore_v1.base_vector_query": None,
        "google.cloud": None,
    }
    try:
        with pytest.MonkeyPatch().context() as mp:
            for k, v in google_mask.items():
                mp.setitem(sys.modules, k, v)
            mod = importlib.import_module(mod_key)
            mock_client = MagicMock()
            with pytest.raises(ImportError):
                mod.FirestoreVectorStore(client=mock_client)
    finally:
        if original is not None:
            sys.modules[mod_key] = original
        elif mod_key in sys.modules:
            del sys.modules[mod_key]


# ---------------------------------------------------------------------------
# Task 1.3b: Upsert — set with merge=True
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_firestore_upsert_calls_set_with_merge() -> None:
    """Each vector must call collection.document(id).set(payload, merge=True)."""
    mock_doc_ref = AsyncMock()
    mock_collection = MagicMock()
    mock_collection.document.return_value = mock_doc_ref

    mock_client = MagicMock()
    mock_client.collection.return_value = mock_collection

    store = _make_store(client=mock_client)
    vec = _make_vector(id="v1", values=[0.5, 0.5, 0.0])

    await store.upsert([vec])

    mock_collection.document.assert_called_once_with("v1")
    mock_doc_ref.set.assert_awaited_once()
    call_kwargs = mock_doc_ref.set.call_args
    payload = call_kwargs[0][0]  # first positional arg
    assert payload["id"] == "v1"
    assert list(payload["embedding"]) == [0.5, 0.5, 0.0]
    # merge=True must be set
    assert call_kwargs[1].get("merge") is True or (
        len(call_kwargs[0]) > 1 and call_kwargs[0][1] is True
    )


@pytest.mark.asyncio
async def test_firestore_upsert_payload_contains_namespace_and_metadata() -> None:
    mock_doc_ref = AsyncMock()
    mock_collection = MagicMock()
    mock_collection.document.return_value = mock_doc_ref
    mock_client = MagicMock()
    mock_client.collection.return_value = mock_collection

    store = _make_store(client=mock_client)
    vec = _make_vector(id="v2", namespace="ns-a", metadata={"source": "wiki"})

    await store.upsert([vec])

    payload = mock_doc_ref.set.call_args[0][0]
    assert payload["namespace"] == "ns-a"
    assert payload["metadata"] == {"source": "wiki"}


# ---------------------------------------------------------------------------
# Task 1.3c: Search — namespace and metadata filter .where() chaining
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_firestore_search_adds_namespace_where_clause() -> None:
    """search(namespace='ns-a') must call .where(filter='namespace', op_string='==', value='ns-a')."""
    store, mock_collection, mock_query = _make_search_mocks(docs=[])
    await store.search([1.0, 0.0, 0.0], namespace="ns-a")

    # Strict: verify exact keyword args used in the .where() call
    mock_collection.where.assert_called_once_with(filter="namespace", op_string="==", value="ns-a")


@pytest.mark.asyncio
async def test_firestore_search_adds_metadata_filter_where_clause() -> None:
    """search(filter={'status': 'active'}) must call .where(filter='metadata.status', op_string='==', value='active')."""
    store, mock_collection, mock_query = _make_search_mocks(docs=[])
    await store.search([1.0, 0.0, 0.0], filter={"status": "active"})

    # Strict: when no namespace, filter .where() is called directly on collection
    mock_collection.where.assert_called_once_with(
        filter="metadata.status", op_string="==", value="active"
    )


# ---------------------------------------------------------------------------
# Task 1.3d: Score conversion — 1.0 - distance
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_firestore_search_score_is_one_minus_distance() -> None:
    """score must equal 1.0 - distance returned by Firestore."""
    distance = 0.3
    doc = _make_fake_doc("v1", distance=distance)
    store, _, _ = _make_search_mocks(docs=[doc])

    results = await store.search([1.0, 0.0, 0.0])
    assert len(results) == 1
    assert abs(results[0].score - (1.0 - distance)) < 1e-9


@pytest.mark.asyncio
async def test_firestore_search_multiple_results_scores() -> None:
    """Triangulation: two docs with different distances → two different scores."""
    docs = [_make_fake_doc("v1", distance=0.2), _make_fake_doc("v2", distance=0.5)]
    store, _, _ = _make_search_mocks(docs=docs)

    results = await store.search([1.0, 0.0, 0.0])
    scores = {r.id: r.score for r in results}
    assert abs(scores["v1"] - 0.8) < 1e-9
    assert abs(scores["v2"] - 0.5) < 1e-9


# ---------------------------------------------------------------------------
# Task 1.3e: Index error preservation
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_firestore_search_propagates_index_error() -> None:
    """FailedPrecondition errors from Firestore must propagate wrapped in VectorStoreError, preserving original message."""
    from ezrag.core.errors import VectorStoreError

    store, mock_collection, mock_query = _make_search_mocks(docs=[], raise_on_find_nearest=True)
    with pytest.raises(VectorStoreError) as exc_info:
        await store.search([1.0, 0.0, 0.0])

    # Original Firestore guidance link must be preserved in the error message
    assert "FAILED_PRECONDITION" in str(exc_info.value)
    assert "https://" in str(exc_info.value)


# ---------------------------------------------------------------------------
# Private helpers for search mocks
# ---------------------------------------------------------------------------

def _make_fake_doc(doc_id: str, distance: float = 0.2) -> MagicMock:
    doc = MagicMock()
    doc.id = doc_id
    doc.to_dict.return_value = {
        "id": doc_id,
        "embedding": [1.0, 0.0, 0.0],
        "content": "test content",
        "metadata": {},
        "document_id": "doc1",
        "chunk_index": 0,
        "namespace": None,
    }
    doc.get.return_value = distance
    return doc


def _make_search_mocks(
    docs: list,
    raise_on_find_nearest: bool = False,
) -> tuple:
    """Build a mock chain: client -> collection -> query -> find_nearest."""
    # find_nearest result
    if raise_on_find_nearest:
        async def _fake_stream():
            raise Exception("FAILED_PRECONDITION: index missing https://...")
            yield  # make it an async generator

        mock_vq = MagicMock()
        mock_vq.stream = _fake_stream
    else:
        async def _stream():
            for d in docs:
                yield d

        mock_vq = MagicMock()
        mock_vq.stream = _stream

    mock_query = MagicMock()
    mock_query.find_nearest.return_value = mock_vq
    mock_query.where.return_value = mock_query  # chain

    mock_collection = MagicMock()
    mock_collection.where.return_value = mock_query
    mock_collection.find_nearest.return_value = mock_vq  # no-filter path

    mock_client = MagicMock()
    mock_client.collection.return_value = mock_collection

    store = _make_store(client=mock_client)
    return store, mock_collection, mock_query
