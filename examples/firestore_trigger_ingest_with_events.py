"""storage_trigger_ingest_with_events.py — Cloud Storage trigger + ezrag + EventSink.

This example shows a COMPLETE indexing flow owned by the integrating app:

1. A file is uploaded to the ``documents/`` directory in Cloud Storage (Firebase / Google Cloud Storage).
2. A Cloud Function receives the Storage finalize event.
3. The function downloads the file content and builds an ``ezrag`` client with:
   - a custom chunker,
   - an embedder,
   - a Firestore vector store,
   - and an EventSink that writes observability events to Firestore.
4. ``sdk.ingest(...)`` chunks the document, creates embeddings, and stores vectors.
5. EventSink persists telemetry into a dedicated events collection.

IMPORTANT:
- Source files live in Cloud Storage (bucket / directory). Vector documents and event
  documents should live in SEPARATE Firestore collections.
- The file content is read as text (UTF-8). For PDFs, office docs, images, etc. you
  would add extraction logic BEFORE creating the ``Document`` — ezrag only handles text.
- The infrastructure (collections, retention, dashboards, security rules) is
  controlled by YOUR application, not by ezrag.

Prerequisites (install in YOUR app environment — not part of ezrag core):
  pip install "ezrag[openai,gcp]" functions-framework google-events

Environment variables:
  GCP_PROJECT        — your Google Cloud project ID
  OPENAI_API_KEY     — your OpenAI API key
  VECTOR_COLLECTION  — collection used for vector documents
  EVENTS_COLLECTION  — collection used for telemetry events

Deploy this function as a Cloud Storage trigger for object finalize events on your
bucket, filtered to the ``documents/`` prefix (or the prefix your app uses).

Local run:
  functions-framework --target=on_file_uploaded --signature-type=cloudevent
"""
import asyncio
import inspect
import json
import os
from typing import Any

import functions_framework  # type: ignore[import-untyped]
from cloudevents.http import CloudEvent  # type: ignore[import-untyped]
from dotenv import load_dotenv
from google.cloud.firestore import AsyncClient  # type: ignore[import]
from google.cloud.storage import Client as StorageClient  # type: ignore[import]

from ezrag import Chunk, Document, EventSink, RagEvent, rag
from ezrag.embeddings import OpenAIEmbedder
from ezrag.stores import FirestoreVectorStore

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Only process files uploaded under this prefix in the storage bucket.
STORAGE_PREFIX = "documents/"


# ---------------------------------------------------------------------------
# 1) Custom chunker owned by the integrating app
# ---------------------------------------------------------------------------
#
# This chunker is NOT part of ezrag core. It lives in your app and follows the
# same chunker protocol expected by ``rag(chunker=...)``.
#
# For storage-triggered ingest, you may want a different chunker depending on
# the file type (e.g. MarkdownChunker for .md files, RecursiveChunker for
# plain text). This example keeps the paragraph splitter for simplicity.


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
# 2) EventSink owned by the integrating app
# ---------------------------------------------------------------------------
#
# ezrag emits structured ``RagEvent`` objects.
# YOUR app decides how to persist them. Here we write each event into a
# dedicated Firestore collection used only for observability / analytics.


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
# 3) Helpers to decode Storage event payloads and download files
# ---------------------------------------------------------------------------
#
# Cloud Storage trigger events arrive as CloudEvents. The event data contains
# the bucket name and object path (name). We use these to download the file
# content via the Google Cloud Storage client.
#
# The storage object metadata (contentType, size, etc.) is included as
# document metadata so it can be used later for filtering or analytics.


def _extract_storage_object(cloud_event: CloudEvent) -> dict[str, Any]:
    """Extract bucket, name, and metadata from a Storage CloudEvent.

    Storage events can arrive in different formats depending on the GCP runtime:
    - Cloud Functions 2nd gen / Cloud Run: protobuf-encoded data in cloud_event.data
    - Eventarc with JSON content-type: raw JSON in cloud_event.data

    This helper tries both.
    """
    raw_data = cloud_event.data
    if raw_data is None:
        raise ValueError("CloudEvent data is empty — expected Storage object data")

    # Try protobuf decoding first (consistent with the Firestore example pattern).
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
        data = json.loads(raw_data if isinstance(raw_data, str) else raw_data.decode("utf-8"))
        return data
    except (json.JSONDecodeError, UnicodeDecodeError, AttributeError):
        raise ValueError(
            "Could not decode Storage event data. "
            "Ensure the trigger uses CloudEvent format."
        ) from None


def _document_from_storage_event(cloud_event: CloudEvent) -> Document[Any]:
    """Download a file from Cloud Storage and build an ezrag Document.

    The storage object path (name) is used as the document ID. This provides
    traceability: every chunk stored in the vector collection references the
    original file via its ``document_id``.
    """
    obj = _extract_storage_object(cloud_event)

    bucket_name = obj.get("bucket")
    object_name = obj.get("name")

    if not bucket_name or not object_name:
        raise ValueError(
            f"Storage event missing required fields: bucket={bucket_name!r}, name={object_name!r}"
        )

    # Guard: only process files under the configured prefix.
    if not object_name.startswith(STORAGE_PREFIX):
        raise ValueError(
            f"Skipping object {object_name!r} — not under {STORAGE_PREFIX!r} prefix"
        )

    # Download the file content as text.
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

    # Build metadata from the storage object properties.
    # This travels with every chunk, enabling filtering by file type, bucket, etc.
    metadata: dict[str, Any] = {
        "storage_bucket": bucket_name,
        "storage_path": object_name,
        "content_type": obj.get("contentType", "unknown"),
        "size": obj.get("size", 0),
    }
    # Preserve any custom metadata set on the storage object.
    if "metadata" in obj and isinstance(obj["metadata"], dict):
        metadata["custom_metadata"] = obj["metadata"]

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


# ---------------------------------------------------------------------------
# 4) Actual indexing function
# ---------------------------------------------------------------------------
#
# Same ezrag pipeline as the Firestore trigger version:
# - runs the custom chunker,
# - asks the embedder for vectors,
# - stores vectors in Firestore,
# - and emits observability events through the injected EventSink.
#
# The ``namespace`` parameter is not used here (the storage path already acts
# as a natural partition), but you can set it if you want logical grouping.


async def _index_document(document: Document[Any]) -> None:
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


# ---------------------------------------------------------------------------
# 5) Cloud Storage trigger entrypoint
# ---------------------------------------------------------------------------
#
# Google Cloud invokes this function when an object is finalized (uploaded or
# overwritten) in your Cloud Storage bucket. It is recommended to configure
# the trigger with an event filter for ``documents/`` to avoid processing
# unrelated uploads.


@functions_framework.cloud_event
def on_file_uploaded(cloud_event: CloudEvent) -> None:
    document = _document_from_storage_event(cloud_event)
    asyncio.run(_index_document(document))
