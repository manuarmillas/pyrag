"""fastapi_postgres_sink.py — FastAPI app with PostgreSQL-backed EventSink.

This example demonstrates how an integrating application can capture pyrag
telemetry events and persist them to an integrator-owned PostgreSQL table
using ``asyncpg``.  The ``ezrag`` core package is NOT modified; persistence
is handled entirely in this application layer.

Prerequisites (install in YOUR app environment — not part of pyrag):
  pip install fastapi uvicorn asyncpg

  Environment variables (set in .env or shell):
    DATABASE_URL   — asyncpg DSN, e.g. postgresql://user:pass@localhost/mydb
    OPENAI_API_KEY — your OpenAI API key

  Create the events table once in your database:
    CREATE TABLE IF NOT EXISTS rag_events (
        id            BIGSERIAL PRIMARY KEY,
        name          TEXT      NOT NULL,
        correlation_id TEXT     NOT NULL,
        pipeline      TEXT      NOT NULL,
        step          TEXT,
        error         TEXT,
        ts            DOUBLE PRECISION NOT NULL,
        payload       JSONB     NOT NULL DEFAULT '{}'
    );

Run: uvicorn examples.fastapi_postgres_sink:app --reload
"""
import json
import os
from contextlib import asynccontextmanager
from typing import Any

import asyncpg  # type: ignore[import]
from dotenv import load_dotenv
from fastapi import FastAPI, Request  # type: ignore[import-untyped]

from ezrag import Document, EventSink, RagEvent, rag
from ezrag.embeddings import OpenAIEmbedder
from ezrag.generators import OpenAIGenerator

load_dotenv()


# ---------------------------------------------------------------------------
# Integrator-owned EventSink — persistence lives HERE, not in pyrag core
# ---------------------------------------------------------------------------


class PostgresEventSink:
    """Persist RAG telemetry events to an integrator-owned Postgres table."""

    def __init__(self, pool: Any) -> None:
        self._pool = pool

    async def emit(self, event: RagEvent) -> None:
        await self._pool.execute(
            """
            INSERT INTO rag_events (name, correlation_id, pipeline, step, error, ts, payload)
            VALUES ($1, $2, $3, $4, $5, $6, $7)
            """,
            event.name,
            event.correlation_id,
            event.pipeline,
            event.step,
            event.error,
            event.ts,
            json.dumps(event.payload),
        )


# ---------------------------------------------------------------------------
# FastAPI lifespan — manages the asyncpg connection pool
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):  # type: ignore[type-arg]
    database_url = os.environ["DATABASE_URL"]
    pool: Any = await asyncpg.create_pool(dsn=database_url)
    app.state.event_sink = PostgresEventSink(pool=pool)
    yield
    await pool.close()


app = FastAPI(lifespan=lifespan)


# ---------------------------------------------------------------------------
# Route — wires event_sink from app.state into the pyrag SDK
# ---------------------------------------------------------------------------


@app.post("/ask")
async def ask(request: Request) -> dict[str, Any]:
    api_key = os.environ["OPENAI_API_KEY"]
    sdk = rag(
        embedder=OpenAIEmbedder(api_key=api_key),
        generator=OpenAIGenerator(api_key=api_key),
        event_sink=request.app.state.event_sink,
    )
    body = await request.json()
    query_text: str = body.get("query", "")
    result = await sdk.generate(query_text)
    return {"answer": result.answer}


# ---------------------------------------------------------------------------
# Ingest helper — example: seed a few documents on startup
# ---------------------------------------------------------------------------


async def seed_documents(event_sink: EventSink) -> None:
    """Ingest sample documents; typically called once at application start."""
    api_key = os.environ.get("OPENAI_API_KEY", "")
    sdk = rag(
        embedder=OpenAIEmbedder(api_key=api_key),
        event_sink=event_sink,
    )
    await sdk.ingest([
        Document(content="RAG combines retrieval with language generation."),
        Document(content="asyncpg provides fast async PostgreSQL access."),
        Document(content="FastAPI makes building Python web APIs straightforward."),
    ])
