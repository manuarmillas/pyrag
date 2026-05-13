# Quickstart

## Install

```bash
pip install pyrag
```

## First RAG flow (local, no external services)

```python
import asyncio
from pyrag import rag, Document

async def main() -> None:
    sdk = rag()  # defaults: LocalEmbedder + InMemoryVectorStore
    await sdk.ingest([
        Document(content="The sky is blue."),
        Document(content="RAG combines retrieval with generation."),
    ])
    result = await sdk.query("sky", top_k=3)
    for r in result.results:
        print(r.content, r.score)

asyncio.run(main())
```

## What `rag()` does

`rag()` is a factory that returns a `RAGClient`. All parameters are optional:

```python
from pyrag import rag
from pyrag.embeddings import OpenAIEmbedder
from pyrag.stores import InMemoryVectorStore
from pyrag.generators import OpenAIGenerator
from pyrag.chunkers import RecursiveChunker

sdk = rag(
    embedder=OpenAIEmbedder(api_key="..."),
    store=InMemoryVectorStore(),
    generator=OpenAIGenerator(api_key="..."),
    chunker=RecursiveChunker(max_chunk_size=1000, chunk_overlap=200),
)
```

See [docs/adapters.md](adapters.md) for all available adapters.

## Next steps

- [docs/extras.md](extras.md) — install optional dependencies
- [docs/operations.md](operations.md) — ingest, query, generate, generate_stream
- [examples/](../examples/) — runnable scripts
