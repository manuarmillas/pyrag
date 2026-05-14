# Adapters

ezrag adapters are organized into four public namespaces that lazy-load optional dependencies.

## Embeddings (`ezrag.embeddings`)

```python
from ezrag.embeddings import OpenAIEmbedder, OllamaEmbedder
```

| Adapter | Extra | Use case |
|---------|-------|---------|
| `LocalEmbedder` (default) | none | Development / testing — fake vectors |
| `OpenAIEmbedder` | `ezrag[openai]` | Production — OpenAI text-embedding models |
| `OllamaEmbedder` | `ezrag[ollama]` | Local LLM — Ollama embedding models |

## Stores (`ezrag.stores`)

```python
from ezrag.stores import InMemoryVectorStore, FirestoreVectorStore
```

| Adapter | Extra | Use case |
|---------|-------|---------|
| `InMemoryVectorStore` (default) | none | Development / demos — in-process memory |
| `FirestoreVectorStore` | `ezrag[firestore]` | Production — GCP Firestore native vector search |

## Generators (`ezrag.generators`)

```python
from ezrag.generators import OpenAIGenerator, OllamaGenerator
```

| Adapter | Extra | Use case |
|---------|-------|---------|
| `OpenAIGenerator` | `ezrag[openai]` | Production — OpenAI chat completion |
| `OllamaGenerator` | `ezrag[ollama]` | Local LLM — Ollama chat completion |

## Chunkers (`ezrag.chunkers`)

```python
from ezrag.chunkers import PassthroughChunker, RecursiveChunker, MarkdownChunker, SemanticChunker
```

See [docs/chunkers.md](chunkers.md) for details.

## Default (local/dev) adapters

When you call `rag()` without arguments:
- Embedder: `LocalEmbedder` — deterministic fake vectors, no external service needed
- Store: `InMemoryVectorStore` — in-process, ephemeral

These defaults let you develop and test without any API keys or running services.
