"""FirestoreVectorStore: Google Cloud Firestore adapter for VectorStorePort."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from ezrag.core.errors import MissingDependencyError, VectorStoreError
from ezrag.core.models import MetadataFilter, SearchResult, Vector, VectorValues


class FirestoreVectorStore(Mapping[str, Any]):
    """VectorStorePort implementation backed by Google Cloud Firestore vector search."""

    def __init__(
        self,
        client: Any,
        collection: str = "vectors",
        embedding_field: str = "embedding",
        distance_result_field: str = "distance",
    ) -> None:
        try:
            from google.cloud.firestore_v1.vector import Vector as FirestoreVector
            from google.cloud.firestore_v1.base_vector_query import DistanceMeasure
        except ImportError as exc:
            raise MissingDependencyError(
                "google-cloud-firestore is required to use FirestoreVectorStore. "
                "Install it with: pip install 'ezrag[gcp]' (or 'ezrag[firestore]' for minimal install)"
            ) from exc

        self._client = client
        self._collection = collection
        self._embedding_field = embedding_field
        self._distance_result_field = distance_result_field
        self._firestore_vector_cls = FirestoreVector
        self._distance_measure_cls = DistanceMeasure

    async def upsert(self, vectors: Sequence[Vector[Any]]) -> None:
        col = self._client.collection(self._collection)
        for vec in vectors:
            payload: dict[str, Any] = {
                "id": vec.id,
                self._embedding_field: self._firestore_vector_cls(vec.values),
                "content": vec.content,
                "metadata": dict(vec.metadata),
                "document_id": vec.document_id,
                "chunk_index": vec.chunk_index,
                "namespace": vec.namespace,
            }
            try:
                await col.document(vec.id).set(payload, merge=True)
            except Exception as exc:
                raise VectorStoreError(f"Firestore upsert failed: {exc}") from exc

    async def search(
        self,
        vector: VectorValues,
        *,
        top_k: int = 5,
        namespace: str | None = None,
        filter: MetadataFilter | None = None,
    ) -> list[SearchResult[Any]]:
        col = self._client.collection(self._collection)
        query: Any = col

        if namespace is not None:
            query = query.where(filter="namespace", op_string="==", value=namespace)

        if filter is not None:
            for key, val in filter.items():
                query = query.where(
                    filter=f"metadata.{key}", op_string="==", value=val
                )

        try:
            vq = query.find_nearest(
                vector_field=self._embedding_field,
                query_vector=self._firestore_vector_cls(vector),
                distance_measure=self._distance_measure_cls.COSINE,
                limit=top_k,
                distance_result_field=self._distance_result_field,
            )
            results: list[SearchResult[Any]] = []
            async for doc in vq.stream():
                data = doc.to_dict()
                distance = float(doc.get(self._distance_result_field))
                score = 1.0 - distance
                results.append(
                    SearchResult(
                        id=doc.id,
                        score=score,
                        content=data.get("content", ""),
                        metadata=data.get("metadata", {}),
                        document_id=data.get("document_id"),
                        chunk_index=data.get("chunk_index"),
                        namespace=data.get("namespace"),
                    )
                )
            return results
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(str(exc)) from exc

    # Mapping protocol stubs
    def __getitem__(self, key: str) -> Any:
        raise KeyError(key)

    def __iter__(self):  # type: ignore[override]
        return iter([])

    def __len__(self) -> int:
        return 0
