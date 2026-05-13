# Limitations (Beta)

pyrag is in beta. The following limitations apply:

## In-memory persistence

`InMemoryVectorStore` stores vectors in process memory only. Data is lost when the process exits. For persistent storage, use `FirestoreVectorStore` (see [docs/stores.md](stores.md)).

## Streaming support

`generate_stream()` is supported by `OpenAIGenerator` only. `OllamaGenerator` does not yet support streaming — it returns the full response at the end of the call.

## Sequential embedding (Ollama)

`OllamaEmbedder.embed_documents()` sends one HTTP request per text in sequence. Concurrent embedding is out of scope for this adapter in the current release.

## No PostgreSQL vector store

pyrag does not include a PostgreSQL-based vector store adapter in the current release. The supported vector store for production workloads is `FirestoreVectorStore`.

## Index management (Firestore)

`FirestoreVectorStore` does not create Firestore vector indexes at runtime. You must create the required composite + vector indexes before running searches. See [docs/stores.md](stores.md) for instructions.

## No Sphinx / MkDocs

Documentation is plain Markdown. A rendered docs site is not available in the beta release.
