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
