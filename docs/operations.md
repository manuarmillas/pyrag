# Operations

All operations are async and available on the `RAGClient` returned by `rag()`.

## ingest

Index a list of `Document` objects.

```python
from ezrag import rag, Document

sdk = rag()
await sdk.ingest([
    Document(content="The sky is blue.", metadata={"source": "wiki"}),
    Document(content="RAG combines retrieval with generation."),
])
```

Optional `namespace` isolates documents into a logical partition:

```python
await sdk.ingest(docs, namespace="project-alpha")
```

## query

Retrieve the most relevant chunks for a query string.

```python
result = await sdk.query("What is RAG?", top_k=5)
for chunk in result.results:
    print(chunk.content, chunk.score)
```

## generate

Retrieve relevant context and generate an answer.

```python
answer = await sdk.generate("Explain RAG simply", top_k=5)
print(answer.answer)
```

## generate_stream

Stream the generated answer token by token.

```python
stream = await sdk.generate_stream("Explain RAG step by step")
async for token in stream:
    print(token, end="", flush=True)
```

**Support**:
- OpenAI generator: streaming supported
- Ollama generator: streaming not yet supported (returns full response at end)

## Namespace behavior

`query`, `generate`, and `generate_stream` all accept an optional `namespace` parameter:

```python
result = await sdk.query("sky", namespace="project-alpha")
```

When `namespace=None` (default), all documents are searched regardless of namespace.
