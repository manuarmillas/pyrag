# pyrag

A modular, hexagonal-architecture RAG SDK for Python.

`pyrag` provides:
- pluggable embedders, vector stores, generators, and chunkers
- async ingest / query / generate / generate_stream flows
- local-first defaults for development
- optional production adapters via extras

## Installation

```bash
pip install pyrag

# optional extras
pip install "pyrag[openai]"
pip install "pyrag[ollama]"
pip install "pyrag[firestore]"
```

## Public API

### Recommended style

```python
import asyncio

from pyrag import rag, Document
from pyrag.embeddings import OpenAIEmbedder
from pyrag.stores import InMemoryVectorStore
from pyrag.generators import OpenAIGenerator
from pyrag.chunkers import RecursiveChunker


async def main() -> None:
    sdk = rag(
        embedding=OpenAIEmbedder(api_key="..."),
        store=InMemoryVectorStore(),
        generator=OpenAIGenerator(api_key="..."),
        chunker=RecursiveChunker(max_chunk_size=1000, chunk_overlap=200),
    )

    await sdk.ingest([
        Document(content="RAG combines retrieval with generation.")
    ])

    result = await sdk.query("What is RAG?")
    answer = await sdk.generate("Explain RAG simply")

    print(result.results)
    print(answer.answer)


asyncio.run(main())
```

### Backward-compatible style

```python
from pyrag import RAGClient
from pyrag.adapters.embeddings.openai import OpenAIEmbedder
from pyrag.adapters.stores.memory import InMemoryVectorStore

sdk = RAGClient(
    embedder=OpenAIEmbedder(api_key="..."),
    store=InMemoryVectorStore(),
)
```

Both styles are supported.

## Default local usage

If you instantiate `RAGClient()` without arguments, `pyrag` uses:
- `FakeEmbedder`
- `InMemoryVectorStore`
- default passthrough chunking

```python
import asyncio

from pyrag import RAGClient, Document


async def main() -> None:
    sdk = RAGClient()
    await sdk.ingest([Document(content="The sky is blue.")])
    result = await sdk.query("sky", top_k=3)
    generated = await sdk.generate("Explain what the document says")

    print([r.content for r in result.results])
    print(generated.answer)


asyncio.run(main())
```

## Package structure

```
src/pyrag/
  core/
    ports/
      chunker.py
      embeddings.py
      events.py
      generator.py
      reranker.py
      vector_store.py
    pipeline/
      generate.py
      generate_stream.py
      ingest.py
      query.py
      retrieval.py
    errors.py
    models.py
    validation.py
  adapters/
    chunking/
      markdown.py
      passthrough.py
      recursive.py
      semantic.py
    embeddings/
      fake.py
      ollama.py
      openai.py
    generation/
      ollama.py
      openai.py
    stores/
      firestore.py
      memory.py
  chunkers/
  embeddings/
  generators/
  stores/
  facade.py
  __init__.py
```

## Main capabilities

- `await sdk.ingest(...)`
- `await sdk.query(...)`
- `await sdk.generate(...)`
- `await sdk.generate_stream(...)`

## Chunkers

Available public imports:

```python
from pyrag.chunkers import (
    PassthroughChunker,
    RecursiveChunker,
    MarkdownChunker,
    SemanticChunker,
)
```

- `PassthroughChunker` — one chunk per document
- `RecursiveChunker` — size-based recursive splitting
- `MarkdownChunker` — headings, paragraphs, fenced code blocks, recursive fallback
- `SemanticChunker` — deterministic sentence grouping using lexical similarity heuristics

## Streaming generation

`generate_stream()` is available at the SDK level:

```python
stream = await sdk.generate_stream("Explain this step by step")
async for token in stream:
    print(token, end="")
```

Current support:
- **OpenAI**: supported
- **Ollama**: not yet supported in streaming mode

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
from pyrag import rag, Document
from pyrag.embeddings import OllamaEmbedder
from pyrag.generators import OllamaGenerator
from pyrag.stores import InMemoryVectorStore
from pyrag.chunkers import MarkdownChunker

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

    client = rag(
        embedding=embedder,
        store=InMemoryVectorStore(),
        generator=generator,
        chunker=MarkdownChunker(max_chunk_size=1200),
    )
    await client.ingest([Document(content="# Sky\n\nThe sky is blue.", id="d1")])
    result = await client.query("sky", top_k=3)
    for r in result.results:
        print(r.content, r.score)

asyncio.run(main())
```

### Injecting a custom httpx client

```python
import httpx
from pyrag.embeddings import OllamaEmbedder

async with httpx.AsyncClient(base_url="http://localhost:11434", timeout=30.0) as client:
    embedder = OllamaEmbedder(client=client)
    vector = await embedder.embed_query("hello")
```

### Limitations

- **Sequential embedding only** — `embed_documents()` sends one HTTP request per text in order.
  Concurrent embedding is out of scope for this adapter.
- **Non-streaming generation only** — `generate()` always sets `stream: false`.
  `generate_stream()` is currently not implemented for Ollama.

---

## Firestore Vector Store

### Setup

```python
from google.cloud.firestore import AsyncClient

from pyrag import rag
from pyrag.embeddings import OpenAIEmbedder
from pyrag.generators import OpenAIGenerator
from pyrag.stores import FirestoreVectorStore
from pyrag.chunkers import SemanticChunker

fs_client = AsyncClient(project="my-gcp-project")
store = FirestoreVectorStore(
    client=fs_client,
    collection="vectors",          # Firestore collection name
    embedding_field="embedding",   # field that holds the vector
    distance_result_field="distance",  # field name for distance result
)

client = rag(
    embedding=OpenAIEmbedder(api_key="..."),
    store=store,
    generator=OpenAIGenerator(api_key="..."),
    chunker=SemanticChunker(max_chunk_size=1000),
)
```

### Metadata filtering

```python
results = await client.query("my query", filter={"status": "active"})
```

## OpenAI Adapters

```python
import asyncio

from pyrag import rag, Document
from pyrag.embeddings import OpenAIEmbedder
from pyrag.generators import OpenAIGenerator
from pyrag.stores import InMemoryVectorStore
from pyrag.chunkers import RecursiveChunker


async def main() -> None:
    sdk = rag(
        embedding=OpenAIEmbedder(api_key="..."),
        store=InMemoryVectorStore(),
        generator=OpenAIGenerator(api_key="..."),
        chunker=RecursiveChunker(max_chunk_size=1000, chunk_overlap=200),
    )

    await sdk.ingest([
        Document(content="RAG combines retrieval with generation.")
    ])

    generated = await sdk.generate("Explain RAG")
    print(generated.answer)

    stream = await sdk.generate_stream("Explain RAG step by step")
    async for token in stream:
        print(token, end="")


asyncio.run(main())
```

## Notes on naming

- Public factory uses `embedding=...`
- `RAGClient(...)` still uses `embedder=...`

That difference exists for backward compatibility.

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
