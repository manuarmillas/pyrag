# Extras & Optional Dependencies

## Extras matrix

| Extra | Install command | What it provides |
|-------|----------------|-----------------|
| `openai` | `pip install "ezrag[openai]"` | `OpenAIEmbedder`, `OpenAIGenerator` (requires `openai` package) |
| `ollama` | `pip install "ezrag[ollama]"` | `OllamaEmbedder`, `OllamaGenerator` (requires `httpx`) |
| `firestore` | `pip install "ezrag[firestore]"` | `FirestoreVectorStore` (requires `google-cloud-firestore`) |
| `pgvector` | `pip install "ezrag[pgvector]"` | `PgVectorStore` (requires `asyncpg`, `pgvector`) |
| `cohere` | `pip install "ezrag[cohere]"` | `CohereReranker` (requires `cohere>=5.0.0`)

No extras are required for local development — `rag()` defaults to `LocalEmbedder` and `InMemoryVectorStore`.

## Environment variables

Configure adapters via `.env` (using [python-dotenv](https://pypi.org/project/python-dotenv/)):

| Variable | Used by |
|----------|---------|
| `OPENAI_API_KEY` | `OpenAIEmbedder`, `OpenAIGenerator` |
| `GOOGLE_APPLICATION_CREDENTIALS` | `FirestoreVectorStore` |

Load them in scripts:

```python
from dotenv import load_dotenv
load_dotenv()
```

## Service prerequisites

- **OpenAI**: valid `OPENAI_API_KEY` + internet access
- **Ollama**: Ollama running locally (`ollama serve`), model pulled (`ollama pull nomic-embed-text`)
- **Firestore**: GCP project with Firestore vector index created, credentials configured

See [docs/environments.md](environments.md) for full setup instructions.
