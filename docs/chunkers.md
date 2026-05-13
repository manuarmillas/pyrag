# Chunkers

Chunkers split `Document` objects into `Chunk` objects before embedding.

## Public imports

```python
from pyrag.chunkers import (
    PassthroughChunker,
    RecursiveChunker,
    MarkdownChunker,
    SemanticChunker,
)
```

## Available chunkers

| Chunker | Description | Best for |
|---------|-------------|---------|
| `PassthroughChunker` | One chunk per document (no splitting) | Short documents, pre-chunked content |
| `RecursiveChunker` | Size-based recursive splitting with overlap | General prose, code |
| `MarkdownChunker` | Split by headings, paragraphs, fenced code blocks | Markdown docs, README files |
| `SemanticChunker` | Deterministic sentence grouping via lexical similarity | Long prose, articles |

## Usage

```python
from pyrag import rag
from pyrag.chunkers import RecursiveChunker

sdk = rag(
    chunker=RecursiveChunker(max_chunk_size=1000, chunk_overlap=200),
)
```

When no chunker is passed, `rag()` uses passthrough chunking (one chunk per document).
