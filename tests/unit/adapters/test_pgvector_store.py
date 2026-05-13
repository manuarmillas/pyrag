"""PgVectorStore adapter tests — strict TDD RED phase (tasks 1.1–1.4)."""
from __future__ import annotations

import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_vector(
    id: str = "v1",
    values: list[float] | None = None,
    namespace: str | None = None,
    metadata: dict | None = None,
):
    from pyrag.core.models import Vector

    return Vector(
        id=id,
        values=values or [1.0, 0.0, 0.0],
        content="test content",
        metadata=metadata or {},
        document_id="doc1",
        chunk_index=0,
        namespace=namespace,
    )


def _make_store(pool=None, connection=None, validate_dependencies: bool = False):
    """Build a PgVectorStore with a mocked pool or connection; skip dep validation by default."""
    from pyrag.adapters.stores.pgvector import PgVectorStore

    if pool is None and connection is None:
        pool = AsyncMock()
    return PgVectorStore(
        pool=pool,
        connection=connection,
        validate_dependencies=validate_dependencies,
    )


def _make_pool_with_acquire(execute_return=None, fetch_return=None):
    """Build pool mock that supports `async with pool.acquire() as conn`."""
    mock_conn = AsyncMock()
    mock_conn.execute = AsyncMock(return_value=execute_return)
    mock_conn.fetch = AsyncMock(return_value=fetch_return or [])

    mock_cm = AsyncMock()
    mock_cm.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_cm.__aexit__ = AsyncMock(return_value=False)

    mock_pool = MagicMock()
    mock_pool.acquire = MagicMock(return_value=mock_cm)

    return mock_pool, mock_conn


# ---------------------------------------------------------------------------
# Task 1.1: Constructor validation
# ---------------------------------------------------------------------------


def test_pgvector_store_raises_if_neither_pool_nor_connection_provided() -> None:
    """Constructor MUST raise ValidationError when neither pool nor connection given."""
    from pyrag.adapters.stores.pgvector import PgVectorStore
    from pyrag.core.errors import ValidationError

    with pytest.raises(ValidationError, match="pool.*connection|connection.*pool"):
        PgVectorStore(validate_dependencies=False)


def test_pgvector_store_raises_if_both_pool_and_connection_provided() -> None:
    """Constructor MUST raise ValidationError when both pool and connection given."""
    from pyrag.adapters.stores.pgvector import PgVectorStore
    from pyrag.core.errors import ValidationError

    with pytest.raises(ValidationError, match="pool.*connection|connection.*pool"):
        PgVectorStore(
            pool=AsyncMock(),
            connection=AsyncMock(),
            validate_dependencies=False,
        )


def test_pgvector_store_instantiates_with_pool() -> None:
    """Constructor succeeds with a pool and validate_dependencies=False."""
    from pyrag.adapters.stores.pgvector import PgVectorStore

    store = PgVectorStore(pool=AsyncMock(), validate_dependencies=False)
    assert store is not None


def test_pgvector_store_instantiates_with_connection() -> None:
    """Constructor succeeds with a connection and validate_dependencies=False."""
    from pyrag.adapters.stores.pgvector import PgVectorStore

    store = PgVectorStore(connection=AsyncMock(), validate_dependencies=False)
    assert store is not None


def test_pgvector_store_raises_missing_dependency_when_asyncpg_absent() -> None:
    """MissingDependencyError raised when asyncpg not installed and validate_dependencies=True."""
    from pyrag.core.errors import MissingDependencyError
    from pyrag.adapters.stores import pgvector as pgvector_mod

    with patch.dict(sys.modules, {"asyncpg": None, "pgvector": None, "pgvector.asyncpg": None}):
        with pytest.raises(MissingDependencyError):
            pgvector_mod.PgVectorStore(pool=MagicMock(), validate_dependencies=True)


# ---------------------------------------------------------------------------
# Task 1.2: Upsert
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pgvector_upsert_executes_insert_on_conflict_sql() -> None:
    """upsert MUST execute INSERT ... ON CONFLICT (id) DO UPDATE SQL."""
    mock_pool, mock_conn = _make_pool_with_acquire()
    store = _make_store(pool=mock_pool)

    vec = _make_vector(id="v1", values=[0.1, 0.2, 0.3])
    await store.upsert([vec])

    assert mock_conn.execute.called
    sql_call = mock_conn.execute.call_args[0][0]
    assert "INSERT" in sql_call.upper()
    assert "ON CONFLICT" in sql_call.upper()
    assert "DO UPDATE" in sql_call.upper()


@pytest.mark.asyncio
async def test_pgvector_upsert_uses_vector_text_cast() -> None:
    """upsert SQL MUST contain a ::vector cast for the embedding parameter."""
    mock_pool, mock_conn = _make_pool_with_acquire()
    store = _make_store(pool=mock_pool)

    await store.upsert([_make_vector(values=[1.0, 2.0, 3.0])])

    sql_call = mock_conn.execute.call_args[0][0]
    assert "::vector" in sql_call.lower()


@pytest.mark.asyncio
async def test_pgvector_upsert_passes_jsonb_metadata_param() -> None:
    """upsert MUST serialize metadata as JSON string for JSONB column."""
    mock_pool, mock_conn = _make_pool_with_acquire()
    store = _make_store(pool=mock_pool)

    await store.upsert([_make_vector(metadata={"source": "wiki"})])

    # Find the args passed to execute — metadata param should be JSON-serialized string
    call_args = mock_conn.execute.call_args[0]
    params = call_args[1:]  # positional params after the SQL string
    # metadata should appear as a JSON string somewhere in params
    param_strs = [str(p) for p in params]
    assert any("wiki" in p for p in param_strs), (
        f"Expected 'wiki' in execute params, got: {params}"
    )


@pytest.mark.asyncio
async def test_pgvector_upsert_does_not_execute_ddl() -> None:
    """upsert MUST NOT execute CREATE TABLE, CREATE EXTENSION or ALTER TABLE."""
    mock_pool, mock_conn = _make_pool_with_acquire()
    store = _make_store(pool=mock_pool)

    await store.upsert([_make_vector()])

    for call in mock_conn.execute.call_args_list:
        sql = call[0][0].upper()
        assert "CREATE" not in sql, f"DDL found in upsert SQL: {sql}"
        assert "ALTER" not in sql, f"DDL found in upsert SQL: {sql}"


@pytest.mark.asyncio
async def test_pgvector_upsert_via_connection_not_pool() -> None:
    """When connection is given instead of pool, upsert calls connection.execute directly."""
    mock_conn = AsyncMock()
    mock_conn.execute = AsyncMock()
    store = _make_store(connection=mock_conn)

    await store.upsert([_make_vector()])

    assert mock_conn.execute.called


# ---------------------------------------------------------------------------
# Task 1.3: Search
# ---------------------------------------------------------------------------


def _make_row(id: str = "v1", distance: float = 0.2) -> MagicMock:
    row = MagicMock()
    row.__getitem__ = MagicMock(side_effect=lambda k: {
        "id": id,
        "score": 1.0 - distance,
        "content": "test content",
        "metadata": {},
        "document_id": "doc1",
        "chunk_index": 0,
        "namespace": None,
    }[k])
    return row


def _make_pool_with_fetch(rows: list) -> tuple:
    mock_conn = AsyncMock()
    mock_conn.fetch = AsyncMock(return_value=rows)

    mock_cm = AsyncMock()
    mock_cm.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_cm.__aexit__ = AsyncMock(return_value=False)

    mock_pool = MagicMock()
    mock_pool.acquire = MagicMock(return_value=mock_cm)

    return mock_pool, mock_conn


@pytest.mark.asyncio
async def test_pgvector_search_uses_cosine_operator() -> None:
    """search SQL MUST use the <=> cosine similarity operator."""
    mock_pool, mock_conn = _make_pool_with_fetch([])
    store = _make_store(pool=mock_pool)

    await store.search([1.0, 0.0, 0.0], top_k=3)

    assert mock_conn.fetch.called
    sql = mock_conn.fetch.call_args[0][0]
    assert "<=>" in sql


@pytest.mark.asyncio
async def test_pgvector_search_respects_top_k() -> None:
    """search MUST include LIMIT $n bound to top_k value."""
    mock_pool, mock_conn = _make_pool_with_fetch([])
    store = _make_store(pool=mock_pool)

    await store.search([1.0, 0.0, 0.0], top_k=7)

    sql_params = mock_conn.fetch.call_args[0][1:]  # params after sql
    assert 7 in sql_params, f"top_k=7 should appear in query params, got {sql_params}"


@pytest.mark.asyncio
async def test_pgvector_search_namespace_where_clause() -> None:
    """search(namespace=...) MUST include a namespace = $n WHERE clause in SQL."""
    mock_pool, mock_conn = _make_pool_with_fetch([])
    store = _make_store(pool=mock_pool)

    await store.search([1.0, 0.0, 0.0], namespace="ns-a")

    sql = mock_conn.fetch.call_args[0][0]
    assert "namespace" in sql.lower()
    sql_params = mock_conn.fetch.call_args[0][1:]
    assert "ns-a" in sql_params, f"namespace 'ns-a' must appear in params, got {sql_params}"


@pytest.mark.asyncio
async def test_pgvector_search_metadata_filter_jsonb_containment() -> None:
    """search(filter={...}) MUST use @> JSONB containment operator in WHERE clause."""
    mock_pool, mock_conn = _make_pool_with_fetch([])
    store = _make_store(pool=mock_pool)

    await store.search([1.0, 0.0, 0.0], filter={"source": "wiki"})

    sql = mock_conn.fetch.call_args[0][0]
    assert "@>" in sql, f"Expected @> in SQL, got: {sql}"
    sql_params = mock_conn.fetch.call_args[0][1:]
    assert any("wiki" in str(p) for p in sql_params), (
        f"Expected filter value in params, got: {sql_params}"
    )


@pytest.mark.asyncio
async def test_pgvector_search_combined_namespace_and_filter() -> None:
    """search with both namespace and filter MUST include both WHERE conditions."""
    mock_pool, mock_conn = _make_pool_with_fetch([])
    store = _make_store(pool=mock_pool)

    await store.search([1.0, 0.0, 0.0], namespace="ns-b", filter={"tag": "ai"})

    sql = mock_conn.fetch.call_args[0][0]
    sql_params = mock_conn.fetch.call_args[0][1:]
    assert "namespace" in sql.lower()
    assert "@>" in sql
    assert "ns-b" in sql_params
    assert any("ai" in str(p) for p in sql_params)


@pytest.mark.asyncio
async def test_pgvector_search_score_is_one_minus_distance() -> None:
    """search results score MUST equal 1.0 - cosine_distance."""
    row = MagicMock()
    row.__getitem__ = MagicMock(side_effect=lambda k: {
        "id": "v1",
        "score": 0.75,  # 1.0 - 0.25
        "content": "hello",
        "metadata": {},
        "document_id": "doc1",
        "chunk_index": 0,
        "namespace": None,
    }[k])

    mock_pool, mock_conn = _make_pool_with_fetch([row])
    store = _make_store(pool=mock_pool)

    results = await store.search([1.0, 0.0, 0.0])
    assert len(results) == 1
    assert abs(results[0].score - 0.75) < 1e-9


@pytest.mark.asyncio
async def test_pgvector_search_returns_search_result_objects() -> None:
    """search MUST return a list of SearchResult with correct field mapping."""
    row = MagicMock()
    row.__getitem__ = MagicMock(side_effect=lambda k: {
        "id": "r1",
        "score": 0.9,
        "content": "the content",
        "metadata": {"x": 1},
        "document_id": "doc99",
        "chunk_index": 3,
        "namespace": "ns-x",
    }[k])

    mock_pool, mock_conn = _make_pool_with_fetch([row])
    store = _make_store(pool=mock_pool)

    results = await store.search([0.5, 0.5, 0.0])
    assert len(results) == 1
    r = results[0]
    assert r.id == "r1"
    assert r.score == 0.9
    assert r.content == "the content"
    assert r.namespace == "ns-x"


# ---------------------------------------------------------------------------
# Task 1.4: Error paths
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pgvector_upsert_wraps_db_error_in_vector_store_error() -> None:
    """DB exceptions during upsert MUST be wrapped in VectorStoreError."""
    from pyrag.core.errors import VectorStoreError

    mock_conn = AsyncMock()
    mock_conn.execute = AsyncMock(side_effect=Exception("connection refused"))
    store = _make_store(connection=mock_conn)

    with pytest.raises(VectorStoreError, match="connection refused"):
        await store.upsert([_make_vector()])


@pytest.mark.asyncio
async def test_pgvector_search_wraps_dimension_mismatch_with_hint() -> None:
    """Dimension mismatch DB error MUST be wrapped in VectorStoreError with a helpful hint."""
    from pyrag.core.errors import VectorStoreError

    mock_conn = AsyncMock()
    mock_conn.fetch = AsyncMock(
        side_effect=Exception("different vector dimensions 3 and 1536")
    )
    store = _make_store(connection=mock_conn)

    with pytest.raises(VectorStoreError) as exc_info:
        await store.search([1.0, 0.0, 0.0])

    err_msg = str(exc_info.value).lower()
    assert "dimension" in err_msg or "vector" in err_msg


@pytest.mark.asyncio
async def test_pgvector_upsert_wraps_dimension_mismatch_with_hint() -> None:
    """Dimension mismatch in upsert MUST be wrapped in VectorStoreError."""
    from pyrag.core.errors import VectorStoreError

    mock_conn = AsyncMock()
    mock_conn.execute = AsyncMock(
        side_effect=Exception("different vector dimensions 3 and 1536")
    )
    store = _make_store(connection=mock_conn)

    with pytest.raises(VectorStoreError) as exc_info:
        await store.upsert([_make_vector()])

    err_msg = str(exc_info.value).lower()
    assert "dimension" in err_msg or "vector" in err_msg
