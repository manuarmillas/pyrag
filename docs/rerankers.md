# Rerankers

## Overview

PyRAG provides three built-in reranker adapters that implement the `RerankerPort` protocol. Each adapter replaces the original retrieval scores with a normalized relevance score in the `[0, 1]` range and returns results sorted in descending order.

## Adapters

### LocalReranker

Zero-dependency keyword-overlap reranker. It tokenizes the query and each document, then computes a Jaccard-like overlap score.

```python
from pyrag.rerankers import LocalReranker

reranker = LocalReranker()
reranked = await reranker.rerank("machine learning", results)
```

- **Latency**: instantaneous (local computation)
- **Fallback**: none — always returns a score
- **Best for**: quick prototyping or offline environments

### CohereReranker

Uses the Cohere v5+ SDK (`cohere.AsyncClientV2`) to rerank results via the hosted API.

```python
from pyrag.rerankers import CohereReranker

reranker = CohereReranker(api_key="YOUR_API_KEY")
reranked = await reranker.rerank("machine learning", results)
```

Install the extra dependency first:

```bash
pip install "pyrag[cohere]"
```

- **Latency**: network round-trip to Cohere API
- **Fallback**: `MissingDependencyError` if `cohere` is not installed
- **Best for**: production workloads where hosted reranking quality matters

You can also inject a pre-configured client for testing:

```python
reranker = CohereReranker(client=my_cohere_client)
```

### LLMReranker

Pointwise LLM scoring reranker. It sends one prompt per result to an injected `GeneratorPort` and parses the first numeric token as the relevance score.

```python
from pyrag.rerankers import LLMReranker
from pyrag.generators import OllamaGenerator

generator = OllamaGenerator(model="llama3")
reranker = LLMReranker(generator=generator)
reranked = await reranker.rerank("machine learning", results)
```

- **Latency**: one LLM call per result (sequential)
- **Fallback**: `0.0` on parse or generation failure (configurable via `fallback_score=`)
- **Best for**: custom ranking logic when no hosted reranker is available

## Common behavior

All adapters:

1. Preserve `SearchResult` metadata, `document_id`, `chunk_index`, and `namespace`.
2. Return **new** `SearchResult` copies rather than mutating the input list.
3. Sort results in **descending** order by the new relevance score.
4. Clamp scores to the `[0, 1]` range.

## Optional dependencies

| Extra | Install command | Required by |
|-------|----------------|-------------|
| `cohere` | `pip install "pyrag[cohere]"` | `CohereReranker` |

No extras are required for `LocalReranker` or `LLMReranker`.
