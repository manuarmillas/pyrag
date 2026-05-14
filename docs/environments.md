# Environments

## Local (no services)

No extras needed. Uses `LocalEmbedder` (fake vectors) and `InMemoryVectorStore`.

```bash
pip install ezrag
```

```python
from ezrag import rag
sdk = rag()
```

---

## OpenAI

```bash
pip install "ezrag[openai]"
```

Create a `.env` file:

```
OPENAI_API_KEY=sk-...
```

```python
import os
from dotenv import load_dotenv
load_dotenv()

from ezrag import rag
from ezrag.embeddings import OpenAIEmbedder
from ezrag.generators import OpenAIGenerator
from ezrag.stores import InMemoryVectorStore

sdk = rag(
    embedder=OpenAIEmbedder(api_key=os.environ["OPENAI_API_KEY"]),
    store=InMemoryVectorStore(),
    generator=OpenAIGenerator(api_key=os.environ["OPENAI_API_KEY"]),
)
```

---

## Ollama (local LLM)

Prerequisites:
1. Install Ollama: https://ollama.com/
2. Start the service: `ollama serve`
3. Pull required models: `ollama pull nomic-embed-text && ollama pull llama3.2`

```bash
pip install "ezrag[ollama]"
```

```python
from ezrag import rag
from ezrag.embeddings import OllamaEmbedder
from ezrag.generators import OllamaGenerator
from ezrag.stores import InMemoryVectorStore

sdk = rag(
    embedder=OllamaEmbedder(model="nomic-embed-text"),
    store=InMemoryVectorStore(),
    generator=OllamaGenerator(model="llama3.2"),
)
```

---

## Firestore (production vector store)

Prerequisites:
1. GCP project with Firestore in Native mode
2. Vector index created on the target collection (see [docs/stores.md](stores.md))
3. Credentials: set `GOOGLE_APPLICATION_CREDENTIALS` or use Application Default Credentials

```bash
pip install "ezrag[firestore]"
```

```python
import os
from dotenv import load_dotenv
load_dotenv()

from google.cloud.firestore import AsyncClient
from ezrag import rag
from ezrag.embeddings import OpenAIEmbedder
from ezrag.generators import OpenAIGenerator
from ezrag.stores import FirestoreVectorStore

fs_client = AsyncClient(project=os.environ["GCP_PROJECT"])
sdk = rag(
    embedder=OpenAIEmbedder(api_key=os.environ["OPENAI_API_KEY"]),
    store=FirestoreVectorStore(client=fs_client, collection="vectors"),
    generator=OpenAIGenerator(api_key=os.environ["OPENAI_API_KEY"]),
)
```
