"""storage_trigger_with_queue.py — Storage trigger → Cloud Tasks → ezrag worker.

ARCHITECTURE (queue pattern):
  Cloud Storage upload ──► CF Trigger (enqueue) ──► Cloud Tasks ──► Worker (ingest) ──► Firestore Vector
                                                         │
                                                    retry + backoff

This example shows the PRODUCTION-READY pattern where:

1. A file is uploaded to ``documents/`` in Cloud Storage.
2. A lightweight Cloud Function fires, validates the file, and enqueues ONLY a
   reference (bucket + path) to Cloud Tasks. No heavy processing here.
3. Cloud Tasks delivers the reference to a worker HTTP endpoint with guaranteed
   delivery, exponential backoff, and rate limiting.
4. The worker downloads the file content, chunks it, creates embeddings via ezrag,
   and stores vectors in Firestore.
5. EventSink persists telemetry independently of the worker lifecycle.

WHY THIS PATTERN?
- The trigger function returns in < 1s — no timeout risk from large files.
- Cloud Tasks handles retries, deduplication, and concurrency control.
- The worker is idempotent: Cloud Tasks can safely retry without duplicating vectors
  (FirestoreVectorStore uses merge=True upserts).
- Worker can run on Cloud Run with longer timeouts (up to 60 min) and better scaling.

DEPLOYMENT:
  1. Deploy the trigger (``on_file_uploaded``) as a Cloud Function with a Storage
     trigger on your bucket, filtered to prefix ``documents/``.
  2. Deploy the worker (``process_ingest_task``) as a Cloud Run service or a
     Cloud Function with HTTP trigger. Set a realistic timeout (e.g. 600s).
  3. Create a Cloud Tasks queue named ``rag-ingest`` in your region.
  4. Set environment variables (see below).

ENVIRONMENT VARIABLES:
  GCP_PROJECT          — Google Cloud project ID
  GCP_REGION           — region for Cloud Tasks (e.g. us-central1)
  TASKS_QUEUE          — Cloud Tasks queue name (default: rag-ingest)
  WORKER_URL           — HTTPS endpoint of the worker (Cloud Run / CF URL)
  SERVICE_ACCOUNT      — service account email for OIDC auth on Cloud Tasks
  OPENAI_API_KEY       — OpenAI API key
  VECTOR_COLLECTION    — Firestore collection for vector documents
  EVENTS_COLLECTION    — Firestore collection for telemetry events

Prerequisites:
  pip install "ezrag[openai,gcp]" functions-framework

Local testing:
  # Terminal 1 — run the worker
  functions-framework --target=process_ingest_task --signature-type=http --port=8080

  # Terminal 2 — simulate a Storage event (trigger → enqueue)
  # (requires Cloud Tasks queue to be configured, or use a test script)
"""
import asyncio
import inspect
import json
import os
from typing import Any

import functions_framework  # type: ignore[import-untyped]
from cloudevents.http import CloudEvent  # type: ignore[import-untyped]
from dotenv import load_dotenv
from flask import Request, Response
from google.cloud.firestore import AsyncClient  # type: ignore[import]
from google.cloud.storage import Client as StorageClient  # type: ignore[import]
from google.cloud.tasks_v2 import CloudTasksClient, HttpMethod, CreateTaskRequest  # type: ignore[import]
from google.protobuf import duration_pb2  # type: ignore[import]

from ezrag import Chunk, Document, EventSink, RagEvent, rag
from ezrag.embeddings import OpenAIEmbedder
from ezrag.stores import FirestoreVectorStore

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

STORAGE_PREFIX = "documents/"

# ---------------------------------------------------------------------------
# Custom chunker (shared by trigger and worker for consistency)
# ---------------------------------------------------------------------------


class ParagraphChunker:
    """Split a document into chunks using blank lines as separators."""

    def chunk(self, document: Document[Any]) -> list[Chunk[Any]]:
        document_id = document.id or ""
        parts = [part.strip() for part in document.content.split("\n\n") if part.strip()]

        chunks: list[Chunk[Any]] = []
        cursor = 0
        for index, part in enumerate(parts):
            start = document.content.find(part, cursor)
            end = start + len(part)
            cursor = end
            chunks.append(
                Chunk(
                    id=f"{document_id}:chunk:{index}",
                    document_id=document_id,
                    chunk_index=index,
                    content=part,
                    start_char=start,
                    end_char=end,
                    metadata=dict(document.metadata or {}),
                )
            )
        return chunks


# ---------------------------------------------------------------------------
# EventSink (shared by trigger and worker for consistent telemetry)
# ---------------------------------------------------------------------------


class FirestoreEventSink:
    """Persist ezrag telemetry events into an integrator-owned Firestore collection."""

    def __init__(self, client: AsyncClient, collection: str = "rag_events") -> None:
        self._client = client
        self._collection = collection

    async def emit(self, event: RagEvent) -> None:
        event_doc: dict[str, Any] = {
            "name": event.name,
            "correlation_id": event.correlation_id,
            "pipeline": event.pipeline,
            "step": event.step,
            "error": event.error,
            "ts": event.ts,
            "payload": event.payload,
        }
        await self._client.collection(self._collection).document().set(event_doc)


# ---------------------------------------------------------------------------
# Cloud Tasks helpers
# ---------------------------------------------------------------------------
#
# The trigger function enqueues a lightweight reference (bucket + path only)
# to Cloud Tasks. The heavy work (download + chunk + embed + store) runs in
# the worker, which is an HTTP endpoint called by Cloud Tasks.
#
# Why pass only the reference and not the file content?
#   - Cloud Tasks payload limit is 1 MB. A typical text file can exceed that.
#   - Worker is idempotent: re-downloading on retry is safe.
#   - Separation of concerns: trigger only handles event validation.


def _build_ingest_task(bucket_name: str, object_name: str, content_type: str, size: int) -> dict[str, Any]:
    """Build the task payload for the worker.

    The worker receives this JSON body and downloads the file from Storage.
    """
    return {
        "bucket": bucket_name,
        "path": object_name,
        "content_type": content_type,
        "size": int(size),
    }


def _enqueue_ingest_task(payload: dict[str, Any]) -> None:
    """Enqueue an ingest task to Cloud Tasks for async processing.

    The task includes an OIDC token so the worker can verify the caller.
    """
    project = os.environ["GCP_PROJECT"]
    region = os.environ.get("GCP_REGION", "us-central1")
    queue_name = os.environ.get("TASKS_QUEUE", "rag-ingest")
    worker_url = os.environ["WORKER_URL"]
    service_account = os.environ.get("SERVICE_ACCOUNT", "")

    client = CloudTasksClient()
    parent = client.queue_path(project, region, queue_name)

    task: dict[str, Any] = {
        "http_request": {
            "http_method": HttpMethod.POST,
            "url": worker_url,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps(payload).encode("utf-8"),
        },
        # Dispatch deadline: how long Cloud Tasks waits for the worker to
        # respond before considering the task failed and retrying.
        "dispatch_deadline": duration_pb2.Duration(seconds=600),
    }

    # OIDC token: the worker receives an authenticated request with the
    # service account identity, so it can verify the caller is Cloud Tasks.
    if service_account:
        task["http_request"]["oidc_token"] = {
            "service_account_email": service_account,
        }

    request = CreateTaskRequest(parent=parent, task=task)
    client.create_task(request=request)


# ---------------------------------------------------------------------------
# Storage event helpers (trigger side)
# ---------------------------------------------------------------------------


def _extract_storage_object(cloud_event: CloudEvent) -> dict[str, Any]:
    """Extract bucket, name, and metadata from a Storage CloudEvent."""
    raw_data = cloud_event.data
    if raw_data is None:
        raise ValueError("CloudEvent data is empty — expected Storage object data")

    # Try protobuf decoding first (GCP Cloud Functions 2nd gen standard).
    try:
        from google.events.cloud.storage_v1 import StorageObjectData  # type: ignore[import]
        from google.protobuf.json_format import MessageToDict  # type: ignore[import]

        event_data = StorageObjectData()
        event_data._pb.ParseFromString(raw_data)
        return MessageToDict(event_data._pb, preserving_proto_field_name=True)
    except Exception:
        pass

    # Fallback: treat as JSON string.
    try:
        return json.loads(raw_data if isinstance(raw_data, str) else raw_data.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, AttributeError):
        raise ValueError(
            "Could not decode Storage event data. "
            "Ensure the trigger uses CloudEvent format."
        ) from None


# ---------------------------------------------------------------------------
# Document download and ingest (worker side)
# ---------------------------------------------------------------------------


def _download_document(bucket_name: str, object_name: str) -> Document[Any]:
    """Download a file from Cloud Storage and build an ezrag Document.

    Called by the worker — NOT by the trigger.
    """
    storage_client = StorageClient()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(object_name)

    try:
        content = blob.download_as_text(encoding="utf-8")
    except Exception as exc:
        raise ValueError(
            f"Failed to download {bucket_name}/{object_name} as text: {exc}"
        ) from exc

    if not content.strip():
        raise ValueError(f"File {bucket_name}/{object_name} is empty")

    # Re-fetch metadata for freshness (the blob may have been updated).
    blob.reload()

    metadata: dict[str, Any] = {
        "storage_bucket": bucket_name,
        "storage_path": object_name,
        "content_type": getattr(blob, "content_type", "unknown"),
        "size": getattr(blob, "size", 0),
    }
    if blob.metadata:
        metadata["custom_metadata"] = dict(blob.metadata)

    return Document(
        id=object_name,
        content=content,
        metadata=metadata,
    )


async def _close_client(client: AsyncClient) -> None:
    """Close the Firestore client whether close() is sync or async."""
    close = getattr(client, "close", None)
    if close is None:
        return
    if inspect.iscoroutinefunction(close):
        await close()
        return
    close()


async def _run_ingest(document: Document[Any]) -> None:
    """Run the full ezrag ingest pipeline: chunk → embed → store → emit events.

    Called by the WORKER, not the trigger.
    """
    api_key = os.environ["OPENAI_API_KEY"]
    gcp_project = os.environ["GCP_PROJECT"]
    vector_collection = os.environ.get("VECTOR_COLLECTION", "document_vectors")
    events_collection = os.environ.get("EVENTS_COLLECTION", "rag_events")

    client = AsyncClient(project=gcp_project)
    try:
        store = FirestoreVectorStore(
            client=client,
            collection=vector_collection,
            embedding_field="embedding",
            distance_result_field="distance",
        )

        event_sink: EventSink = FirestoreEventSink(
            client=client,
            collection=events_collection,
        )

        sdk = rag(
            embedder=OpenAIEmbedder(api_key=api_key),
            store=store,
            chunker=ParagraphChunker(),
            event_sink=event_sink,
        )

        await sdk.ingest([document])
    finally:
        await _close_client(client)


# ===========================================================================
#  ENTRYPOINT 1 — Cloud Function: Storage trigger → enqueue to Cloud Tasks
# ===========================================================================
#
# Deploy this as a Cloud Function triggered by Cloud Storage object finalize
# events. This function is LIGHTWEIGHT — it only validates and enqueues.
# Heavy processing happens in the worker (entrypoint 2).


@functions_framework.cloud_event
def on_file_uploaded(cloud_event: CloudEvent) -> None:
    """Validate the Storage event and enqueue an ingest task to Cloud Tasks.

    This function does NOT download files or run embeddings. It returns in
    under 1 second. The actual work is picked up by ``process_ingest_task``.
    """
    obj = _extract_storage_object(cloud_event)

    bucket_name = obj.get("bucket")
    object_name = obj.get("name")

    if not bucket_name or not object_name:
        raise ValueError(
            f"Storage event missing required fields: bucket={bucket_name!r}, name={object_name!r}"
        )

    # Only process files under the configured prefix.
    if not object_name.startswith(STORAGE_PREFIX):
        print(f"Skipping {object_name!r} — not under {STORAGE_PREFIX!r} prefix")
        return

    content_type = obj.get("contentType", "unknown")
    size = obj.get("size", 0)

    payload = _build_ingest_task(bucket_name, object_name, content_type, size)
    _enqueue_ingest_task(payload)

    print(f"Enqueued ingest task for {bucket_name}/{object_name} ({content_type}, {size} bytes)")


# ===========================================================================
#  ENTRYPOINT 2 — Cloud Tasks worker: HTTP endpoint → download + ingest
# ===========================================================================
#
# Deploy this as a Cloud Run service or a Cloud Function with HTTP trigger.
# Cloud Tasks calls this endpoint with the reference payload.
#
# This function IS heavy — it downloads the file, chunks it, creates
# embeddings, and stores vectors. Timeout should be set accordingly (e.g. 600s).
#
# Idempotency: FirestoreVectorStore uses merge=True upserts, so retrying
# a task will overwrite existing vectors with the same IDs — no duplicates.


@functions_framework.http
def process_ingest_task(request: Request) -> Response:
    """Process an ingest task enqueued by ``on_file_uploaded``.

    Expected JSON body::
        {
            "bucket": "my-bucket",
            "path": "documents/report.txt",
            "content_type": "text/plain",
            "size": 12345
        }

    Returns:
        200 on success (Cloud Tasks considers the task complete).
        500 on failure (Cloud Tasks retries with backoff).
    """
    try:
        payload: dict[str, Any] = request.get_json(silent=True) or {}
    except Exception:
        return Response("Invalid JSON body", status=400)

    bucket_name = payload.get("bucket")
    object_name = payload.get("path")

    if not bucket_name or not object_name:
        return Response("Missing 'bucket' or 'path' in payload", status=400)

    print(f"Worker processing: {bucket_name}/{object_name}")

    try:
        document = _download_document(bucket_name, object_name)
        asyncio.run(_run_ingest(document))
        print(f"Ingest complete: {bucket_name}/{object_name}")
        return Response("OK", status=200)
    except Exception as exc:
        # Log and return 500 so Cloud Tasks retries.
        print(f"Ingest failed for {bucket_name}/{object_name}: {exc}")
        return Response(f"Ingest failed: {exc}", status=500)
