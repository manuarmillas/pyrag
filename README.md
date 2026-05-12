# pyrag

A minimal, hexagonal-architecture RAG SDK for Python.

## Package structure

```
pyrag/
  core/
    ports/
      embeddings.py
      vector_store.py
      generator.py
      reranker.py
      events.py
    pipeline/
      ingest.py
      query.py
    models.py
    errors.py
    validation.py
  adapters/
    embeddings/
      fake.py       # deterministic hash-based embedder (local dev)
    stores/
      memory.py     # in-memory cosine-similarity store (local dev)
  facade.py         # RAGClient — public entry point
  __init__.py
```

## Quick start

```python
import asyncio
from pyrag import RAGClient
from pyrag.core.models import Document

async def main():
    client = RAGClient()  # uses FakeEmbedder + InMemoryVectorStore by default
    await client.ingest([Document(content="The sky is blue.", id="d1")])
    result = await client.query("sky", top_k=3)
    for r in result.results:
        print(r.content, r.score)

asyncio.run(main())
```

## Installation

```bash
pip install pyrag
# with optional extras
pip install "pyrag[openai]"
pip install "pyrag[ollama]"
pip install "pyrag[firestore]"
```

## Ollama Adapters

### Setup

[Ollama](https://ollama.com/) must be running locally (default: `http://localhost:11434`).

```bash
# Install Ollama and pull the required models
ollama pull nomic-embed-text
ollama pull llama3.2
```

Install pyrag with the `ollama` extra (provides `httpx`):

```bash
pip install "pyrag[ollama]"
```

### Usage

```python
import asyncio
from pyrag import RAGClient
from pyrag.core.models import Document
from pyrag.adapters.embeddings.ollama import OllamaEmbedder
from pyrag.adapters.generation.ollama import OllamaGenerator

async def main():
    embedder = OllamaEmbedder(
        model="nomic-embed-text",
        base_url="http://localhost:11434",  # default
    )
    generator = OllamaGenerator(
        model="llama3.2",
        base_url="http://localhost:11434",  # default
        system_prompt="You are a helpful RAG assistant.",
        temperature=0.0,
    )

    client = RAGClient(embedder=embedder, generator=generator)
    await client.ingest([Document(content="The sky is blue.", id="d1")])
    result = await client.query("sky", top_k=3)
    for r in result.results:
        print(r.content, r.score)

asyncio.run(main())
```

### Injecting a custom httpx client

```python
import httpx
from pyrag.adapters.embeddings.ollama import OllamaEmbedder

async with httpx.AsyncClient(base_url="http://localhost:11434", timeout=30.0) as client:
    embedder = OllamaEmbedder(client=client)
    vector = await embedder.embed_query("hello")
```

### Limitations

- **Sequential embedding only** — `embed_documents()` sends one HTTP request per text in order.
  Concurrent embedding is out of scope for this adapter.
- **Non-streaming generation only** — `generate()` always sets `stream: false`.
  Streaming is out of scope.

---

## Firestore Vector Store

### Setup

```python
from google.cloud.firestore import AsyncClient
from pyrag.adapters.stores.firestore import FirestoreVectorStore
from pyrag import RAGClient

# Inject a caller-managed AsyncClient — adapter does not create or own the client
fs_client = AsyncClient(project="my-gcp-project")
store = FirestoreVectorStore(
    client=fs_client,
    collection="vectors",          # Firestore collection name
    embedding_field="embedding",   # field that holds the vector
    distance_result_field="distance",  # field name for distance result
)

client = RAGClient(vector_store=store)
```

### Metadata filtering

```python
results = await client.query("my query", filter={"status": "active"})
```

### Required Firestore indexes (operational, not automated)

Firestore requires vector + composite indexes for efficient search with namespace/metadata filters.
**The adapter does NOT create indexes at runtime** — this is an operational concern.

Before running searches with `namespace` or `filter`, create the necessary indexes via the
Firebase Console or `gcloud` CLI:

```bash
# Example: composite index for namespace + vector field
gcloud firestore indexes composite create \
  --collection-group=vectors \
  --field-config=field-path=namespace,order=ASCENDING \
  --field-config=field-path=embedding,vector-config='{"dimension":1536,"flat":{}}'
```

Missing indexes produce a `VectorStoreError` wrapping a `FAILED_PRECONDITION` gRPC error.
The error message usually contains a direct link to create the required index in the Google Cloud Console.

### Document schema

Each vector is stored as a single Firestore document with this flat structure:

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Vector ID (also the document ID) |
| `embedding` | Vector | Float array (Firestore native vector) |
| `content` | string | Text content |
| `metadata` | map | Arbitrary key-value metadata |
| `document_id` | string | Source document ID |
| `chunk_index` | integer | Chunk position |
| `namespace` | string / null | Logical namespace for isolation |

> **Embedding dimensions** must stay consistent within the collection/index.
