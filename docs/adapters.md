# Adapters

pyrag adapters are organized into four public namespaces that lazy-load optional dependencies.

## Embeddings (`pyrag.embeddings`)

```python
from pyrag.embeddings import OpenAIEmbedder, OllamaEmbedder
```

| Adapter | Extra | Use case |
|---------|-------|---------|
| `LocalEmbedder` (default) | none | Development / testing — fake vectors |
| `OpenAIEmbedder` | `pyrag[openai]` | Production — OpenAI text-embedding models |
| `OllamaEmbedder` | `pyrag[ollama]` | Local LLM — Ollama embedding models |

## Stores (`pyrag.stores`)

```python
from pyrag.stores import InMemoryVectorStore, FirestoreVectorStore
```

| Adapter | Extra | Use case |
|---------|-------|---------|
| `InMemoryVectorStore` (default) | none | Development / demos — in-process memory |
| `FirestoreVectorStore` | `pyrag[firestore]` | Production — GCP Firestore native vector search |

## Generators (`pyrag.generators`)

```python
from pyrag.generators import OpenAIGenerator, OllamaGenerator
```

| Adapter | Extra | Use case |
|---------|-------|---------|
| `OpenAIGenerator` | `pyrag[openai]` | Production — OpenAI chat completion |
| `OllamaGenerator` | `pyrag[ollama]` | Local LLM — Ollama chat completion |

## Chunkers (`pyrag.chunkers`)

```python
from pyrag.chunkers import PassthroughChunker, RecursiveChunker, MarkdownChunker, SemanticChunker
```

See [docs/chunkers.md](chunkers.md) for details.

## Default (local/dev) adapters

When you call `rag()` without arguments:
- Embedder: `LocalEmbedder` — deterministic fake vectors, no external service needed
- Store: `InMemoryVectorStore` — in-process, ephemeral

These defaults let you develop and test without any API keys or running services.
