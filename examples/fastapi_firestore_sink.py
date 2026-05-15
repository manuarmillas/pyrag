"""fastapi_firestore_sink.py — FastAPI app with Firestore-backed EventSink.

This example demonstrates how an integrating application can capture pyrag
telemetry events and persist them as documents in an integrator-owned
Firestore collection.  The ``ezrag`` core package is NOT modified; persistence
is handled entirely in this application layer.

Prerequisites (install in YOUR app environment — not part of pyrag):
  pip install fastapi uvicorn google-cloud-firestore

  Environment variables (set in .env or shell):
    GCP_PROJECT    — your Google Cloud project ID
    OPENAI_API_KEY — your OpenAI API key
    GOOGLE_APPLICATION_CREDENTIALS — path to service-account JSON, or use ADC

  The Firestore collection is created automatically on first document write.
  Ensure Firestore is in Native mode for the project.

Run: uvicorn examples.fastapi_firestore_sink:app --reload
"""
import os
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, Request  # type: ignore[import-untyped]
from google.cloud.firestore import AsyncClient  # type: ignore[import]

from ezrag import Document, EventSink, RagEvent, rag
from ezrag.embeddings import OpenAIEmbedder
from ezrag.generators import OpenAIGenerator

load_dotenv()


# ---------------------------------------------------------------------------
# Integrator-owned EventSink — persistence lives HERE, not in pyrag core
# ---------------------------------------------------------------------------


class FirestoreEventSink:
    """Persist RAG telemetry events as documents in an integrator-owned Firestore collection."""

    def __init__(self, client: AsyncClient, collection: str = "rag_events") -> None:
        self._client = client
        self._collection = collection

    async def emit(self, event: RagEvent) -> None:
        doc_data: dict[str, Any] = {
            "name": event.name,
            "correlation_id": event.correlation_id,
            "pipeline": event.pipeline,
            "step": event.step,
            "error": event.error,
            "ts": event.ts,
            "payload": event.payload,
        }
        await self._client.collection(self._collection).document().set(doc_data)


# ---------------------------------------------------------------------------
# FastAPI lifespan — manages the Firestore async client
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):  # type: ignore[type-arg]
    gcp_project = os.environ["GCP_PROJECT"]
    client = AsyncClient(project=gcp_project)
    app.state.event_sink = FirestoreEventSink(client=client, collection="rag_events")
    yield
    # AsyncClient cleanup — close() is available on google-cloud-firestore >= 2.x
    close = getattr(client, "close", None)
    if close is not None:
        import inspect
        if inspect.iscoroutinefunction(close):
            await close()
        else:
            close()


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
        Document(content="Firestore is a scalable, serverless NoSQL database."),
        Document(content="FastAPI makes building Python web APIs straightforward."),
    ])
