"""PgVectorStore: PostgreSQL pgvector adapter for VectorStorePort."""
from __future__ import annotations

import json
import re
from typing import Any, Sequence

from ezrag.core.errors import MissingDependencyError, ValidationError, VectorStoreError
from ezrag.core.models import MetadataFilter, SearchResult, Vector, VectorValues


# ---------------------------------------------------------------------------
# SQL identifier quoting helpers
# ---------------------------------------------------------------------------

_SAFE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SAFE_DOTTED_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)?$")


def _quote_ident(name: str) -> str:
    """Double-quote a SQL identifier.

    Only identifiers matching ``[A-Za-z_][A-Za-z0-9_]*`` (with one optional
    dot for schema-qualified names) are accepted.  The dot is preserved as-is
    so ``public.vectors`` becomes ``"public"."vectors"``.
    """
    if not _SAFE_DOTTED_RE.match(name):
        raise ValidationError(
            f"Unsafe SQL identifier: {name!r}. "
            "Only letters, digits, underscores and one dot (schema.table) are allowed."
        )
    parts = name.split(".")
    return ".".join(f'"{p}"' for p in parts)


def _vector_to_text(values: VectorValues) -> str:
    """Serialise a float list as a pgvector text literal, e.g. '[1.0,0.5,0.0]'."""
    return "[" + ",".join(str(v) for v in values) + "]"


# ---------------------------------------------------------------------------
# PgVectorStore
# ---------------------------------------------------------------------------


class PgVectorStore:
    """VectorStorePort implementation backed by PostgreSQL + pgvector.

    The adapter requires an injected ``asyncpg.Pool`` *or*
    ``asyncpg.Connection`` — never both, never neither.  The user is
    responsible for creating the table and ``CREATE EXTENSION vector`` before
    first use.  No DDL is executed by this adapter.

    Parameters
    ----------
    pool:
        An asyncpg-compatible connection pool.  Mutually exclusive with
        ``connection``.
    connection:
        An asyncpg-compatible connection.  Mutually exclusive with ``pool``.
    table:
        Qualified or unqualified table name (default: ``"vectors"``).
    validate_dependencies:
        When *True* (default), import-time check for ``asyncpg`` and
        ``pgvector`` raises :class:`MissingDependencyError` if absent.
        Set to *False* in unit tests to skip the live-package check.
    """

    def __init__(
        self,
        *,
        pool: Any | None = None,
        connection: Any | None = None,
        table: str = "vectors",
        validate_dependencies: bool = True,
    ) -> None:
        if validate_dependencies:
            _check_dependencies()

        # Exactly one of pool / connection must be provided
        if pool is None and connection is None:
            raise ValidationError(
                "PgVectorStore requires exactly one of 'pool' or 'connection'."
            )
        if pool is not None and connection is not None:
            raise ValidationError(
                "PgVectorStore accepts either 'pool' or 'connection', not both."
            )

        self._pool = pool
        self._connection = connection
        self._table = _quote_ident(table)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _execute(self, sql: str, *args: Any) -> None:
        """Execute a statement on pool (via acquire) or bare connection."""
        try:
            if self._connection is not None:
                await self._connection.execute(sql, *args)
            else:
                assert self._pool is not None  # guaranteed by constructor
                async with self._pool.acquire() as conn:
                    await conn.execute(sql, *args)
        except VectorStoreError:
            raise
        except Exception as exc:
            raise _wrap_db_error(exc) from exc

    async def _fetch(self, sql: str, *args: Any) -> list[Any]:
        """Fetch rows from pool or bare connection."""
        try:
            if self._connection is not None:
                return await self._connection.fetch(sql, *args)
            else:
                assert self._pool is not None  # guaranteed by constructor
                async with self._pool.acquire() as conn:
                    return await conn.fetch(sql, *args)
        except VectorStoreError:
            raise
        except Exception as exc:
            raise _wrap_db_error(exc) from exc

    # ------------------------------------------------------------------
    # VectorStorePort
    # ------------------------------------------------------------------

    async def upsert(self, vectors: Sequence[Vector[Any]]) -> None:  # type: ignore[override]
        """Upsert vectors using INSERT … ON CONFLICT (id) DO UPDATE."""
        t = self._table
        sql = f"""
INSERT INTO {t}
    (id, embedding, content, metadata, document_id, chunk_index, namespace)
VALUES
    ($1, $2::vector, $3, $4::jsonb, $5, $6, $7)
ON CONFLICT (id) DO UPDATE SET
    embedding   = EXCLUDED.embedding,
    content     = EXCLUDED.content,
    metadata    = EXCLUDED.metadata,
    document_id = EXCLUDED.document_id,
    chunk_index = EXCLUDED.chunk_index,
    namespace   = EXCLUDED.namespace
""".strip()

        for vec in vectors:
            await self._execute(
                sql,
                vec.id,
                _vector_to_text(vec.values),
                vec.content,
                json.dumps(dict(vec.metadata)),
                vec.document_id,
                vec.chunk_index,
                vec.namespace,
            )

    async def search(  # type: ignore[override]
        self,
        vector: VectorValues,
        *,
        top_k: int = 5,
        namespace: str | None = None,
        filter: MetadataFilter | None = None,
    ) -> list[SearchResult[Any]]:
        """Cosine-similarity nearest-neighbour search using the <=> operator."""
        t = self._table
        query_vec = _vector_to_text(vector)

        # Build WHERE clauses dynamically
        conditions: list[str] = []
        params: list[Any] = [query_vec, top_k]
        param_idx = 3  # $1=query vector, $2=top_k already consumed

        if namespace is not None:
            conditions.append(f"namespace = ${param_idx}")
            params.append(namespace)
            param_idx += 1

        if filter is not None:
            conditions.append(f"metadata @> ${param_idx}::jsonb")
            params.append(json.dumps(filter))
            param_idx += 1

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        sql = f"""
SELECT
    id,
    content,
    metadata,
    document_id,
    chunk_index,
    namespace,
    1.0 - (embedding <=> $1::vector) AS score
FROM {t}
{where_clause}
ORDER BY embedding <=> $1::vector
LIMIT $2
""".strip()

        rows = await self._fetch(sql, *params)

        return [
            SearchResult(
                id=row["id"],
                score=float(row["score"]),
                content=row["content"],
                metadata=row["metadata"],
                document_id=row["document_id"],
                chunk_index=row["chunk_index"],
                namespace=row["namespace"],
            )
            for row in rows
        ]


# ---------------------------------------------------------------------------
# Dependency check (separated for easy mocking)
# ---------------------------------------------------------------------------


def _check_dependencies() -> None:
    """Raise MissingDependencyError if asyncpg or pgvector are not installed."""
    missing: list[str] = []
    try:
        import asyncpg  # type: ignore[import-untyped]  # noqa: F401
    except ImportError:
        missing.append("asyncpg>=0.30.0")
    try:
        import pgvector.asyncpg  # type: ignore[import-untyped]  # noqa: F401
    except ImportError:
        missing.append("pgvector>=0.3.0")

    if missing:
        raise MissingDependencyError(
            f"PgVectorStore requires optional extras: {', '.join(missing)}. "
            "Install with: pip install 'ezrag[pgvector]'"
        )


# ---------------------------------------------------------------------------
# DB error wrapping helper
# ---------------------------------------------------------------------------


def _wrap_db_error(exc: Exception) -> VectorStoreError:
    """Wrap a raw DB exception in VectorStoreError, adding hints for common errors."""
    msg = str(exc)
    lower = msg.lower()
    if "dimension" in lower or "vector" in lower:
        hint = (
            f"{msg} — Hint: ensure the query/upsert vector dimension matches "
            "the 'embedding' column dimension defined in the table schema."
        )
        return VectorStoreError(hint)
    return VectorStoreError(msg)
