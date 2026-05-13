# Stores

## In-memory store (default)

`InMemoryVectorStore` keeps vectors in process memory. It is the default and requires no setup.

```python
from pyrag.stores import InMemoryVectorStore

store = InMemoryVectorStore()
```

**Limitations**: data is lost when the process ends. Suitable for development, tests, and demos.

## Firestore vector store (production)

`FirestoreVectorStore` persists vectors in Google Cloud Firestore using native vector search.

```bash
pip install "pyrag[firestore]"
```

```python
from google.cloud.firestore import AsyncClient
from pyrag.stores import FirestoreVectorStore

fs_client = AsyncClient(project="my-gcp-project")
store = FirestoreVectorStore(
    client=fs_client,
    collection="vectors",           # Firestore collection name
    embedding_field="embedding",    # field holding the vector
    distance_result_field="distance",
)
```

### Required indexes

Firestore does NOT create indexes automatically. Before using vector search:

```bash
gcloud firestore indexes composite create \
  --collection-group=vectors \
  --field-config=field-path=namespace,order=ASCENDING \
  --field-config=field-path=embedding,vector-config='{"dimension":1536,"flat":{}}'
```

Missing indexes produce a `VectorStoreError` wrapping a `FAILED_PRECONDITION` error.

### Document schema

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Vector ID (also Firestore document ID) |
| `embedding` | Vector | Float array |
| `content` | string | Text content |
| `metadata` | map | Arbitrary key-value metadata |
| `document_id` | string | Source document ID |
| `chunk_index` | integer | Chunk position |
| `namespace` | string / null | Logical namespace |

Embedding dimensions must stay consistent within the collection.

## PgVector store (PostgreSQL)

`PgVectorStore` persists vectors in PostgreSQL using the [`pgvector`](https://github.com/pgvector/pgvector) extension. It uses raw `asyncpg` connections — no ORM, no auto-migration.

### Installation

```bash
pip install "pyrag[pgvector]"
```

### PostgreSQL prerequisites

Enable the extension and create the table once:

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE vectors (
    id           text PRIMARY KEY,
    embedding    vector(1536),        -- adjust dimension to your embedder
    content      text      NOT NULL,
    metadata     jsonb     NOT NULL DEFAULT '{}',
    document_id  text      NOT NULL,
    chunk_index  integer   NOT NULL,
    namespace    text
);

-- Recommended index for cosine similarity search
CREATE INDEX ON vectors USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
```

> **Note**: The adapter never executes DDL. You MUST create the extension and table before first use.

### Usage with a pool

```python
import asyncpg
from pyrag.stores import PgVectorStore

pool = await asyncpg.create_pool(dsn="postgresql://user:pass@localhost/mydb")

store = PgVectorStore(pool=pool)
```

See [`examples/openai_pgvector.py`](../examples/openai_pgvector.py) for a complete end-to-end example using `rag(...)`, `OpenAIEmbedder`, `OpenAIGenerator`, and `PgVectorStore` together.

### Usage with a single connection

```python
import asyncpg
from pyrag.stores import PgVectorStore

conn = await asyncpg.connect(dsn="postgresql://user:pass@localhost/mydb")

store = PgVectorStore(connection=conn)
```

### Error handling

```python
from pyrag import MissingDependencyError, VectorStoreError

try:
    store = PgVectorStore(pool=pool)
except MissingDependencyError as e:
    print(f"Install extras: {e}")

try:
    results = await store.search(query_vector, top_k=5)
except VectorStoreError as e:
    print(f"DB error: {e}")
```

### Table schema

| Column | Type | Description |
|--------|------|-------------|
| `id` | text PK | Vector ID |
| `embedding` | vector(n) | Float array — dimension must match your embedder |
| `content` | text | Text content |
| `metadata` | jsonb | Arbitrary key-value metadata |
| `document_id` | text | Source document ID |
| `chunk_index` | integer | Chunk position |
| `namespace` | text / null | Logical namespace |
