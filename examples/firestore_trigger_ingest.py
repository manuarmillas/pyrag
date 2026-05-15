"""firestore_trigger_ingest.py — Firestore-triggered indexing with ezrag.

This example shows how an integrating application can react to a Firestore
document-create event, chunk the uploaded document, create embeddings, and
persist vectors into a SEPARATE Firestore collection via ``ezrag``.

Prerequisites (install in YOUR app environment — not part of ezrag core):
  pip install "ezrag[openai,gcp]" functions-framework google-events

  Environment variables:
    GCP_PROJECT      — your Google Cloud project ID
    OPENAI_API_KEY   — your OpenAI API key
    VECTOR_COLLECTION — Firestore collection used for vector documents

Deploy this function as a Firestore on-create trigger for your SOURCE
collection (for example ``document_uploads``). Keep the source collection and
the vector collection separate so vector writes do NOT retrigger the function.

Example local run:
  functions-framework --target=on_document_created --signature-type=cloudevent
"""
import asyncio
import inspect
import os
from typing import Any
from uuid import uuid4

import functions_framework  # type: ignore[import-untyped]
from cloudevents.http import CloudEvent  # type: ignore[import-untyped]
from dotenv import load_dotenv
from google.cloud.firestore import AsyncClient  # type: ignore[import]
from google.events.cloud.firestore import DocumentEventData  # type: ignore[import]
from google.protobuf.json_format import MessageToDict  # type: ignore[import]

from ezrag import Chunk, Document, rag
from ezrag.embeddings import OpenAIEmbedder
from ezrag.stores import FirestoreVectorStore

load_dotenv()


class ParagraphChunker:
    """Simple custom chunker split by blank lines.

    The chunker lives in the integrating app, not in ezrag core. Any object
    with a compatible ``chunk(document)`` method can be injected into ``rag()``.
    """

    def chunk(self, document: Document[Any]) -> list[Chunk[Any]]:
        document_id = document.id or str(uuid4())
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


def _decode_firestore_value(value: dict[str, Any]) -> Any:
    if "stringValue" in value:
        return value["stringValue"]
    if "integerValue" in value:
        return int(value["integerValue"])
    if "doubleValue" in value:
        return float(value["doubleValue"])
    if "booleanValue" in value:
        return bool(value["booleanValue"])
    if "timestampValue" in value:
        return value["timestampValue"]
    if "nullValue" in value:
        return None
    if "arrayValue" in value:
        values = value.get("arrayValue", {}).get("values", [])
        return [_decode_firestore_value(item) for item in values]
    if "mapValue" in value:
        fields = value.get("mapValue", {}).get("fields", {})
        return {key: _decode_firestore_value(item) for key, item in fields.items()}
    return value


def _decode_firestore_fields(fields: dict[str, Any]) -> dict[str, Any]:
    return {key: _decode_firestore_value(value) for key, value in fields.items()}


def _document_from_event(cloud_event: CloudEvent) -> tuple[str, Document[Any], str | None]:
    event_data = DocumentEventData()
    event_data._pb.ParseFromString(cloud_event.data)
    value = MessageToDict(event_data.value._pb, preserving_proto_field_name=True)

    document_name = value.get("name", "")
    document_id = document_name.rsplit("/", maxsplit=1)[-1]
    fields = _decode_firestore_fields(value.get("fields", {}))

    content = str(fields.pop("content", "")).strip()
    namespace = fields.pop("namespace", None)
    metadata = fields

    if not content:
        raise ValueError("Firestore source document must contain a non-empty 'content' field")

    document = Document(
        id=document_id,
        content=content,
        metadata=metadata,
    )
    return document_id, document, namespace if isinstance(namespace, str) else None


async def _close_client(client: AsyncClient) -> None:
    close = getattr(client, "close", None)
    if close is None:
        return
    if inspect.iscoroutinefunction(close):
        await close()
        return
    close()


async def _index_document(document: Document[Any], namespace: str | None) -> None:
    api_key = os.environ["OPENAI_API_KEY"]
    gcp_project = os.environ["GCP_PROJECT"]
    vector_collection = os.environ.get("VECTOR_COLLECTION", "document_vectors")

    client = AsyncClient(project=gcp_project)
    try:
        store = FirestoreVectorStore(
            client=client,
            collection=vector_collection,
            embedding_field="embedding",
            distance_result_field="distance",
        )
        sdk = rag(
            embedder=OpenAIEmbedder(api_key=api_key),
            store=store,
            chunker=ParagraphChunker(), # there are defined chunkers available in ezrag.core.chunkers, but you can also create your own like this one
        )
        await sdk.ingest([document], namespace=namespace)
    finally:
        await _close_client(client)


@functions_framework.cloud_event
def on_document_created(cloud_event: CloudEvent) -> None:
    """Trigger on Firestore document creation and index the uploaded content."""
    _document_id, document, namespace = _document_from_event(cloud_event)
    asyncio.run(_index_document(document, namespace))
