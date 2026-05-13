"""openai_firestore.py — OpenAI embedder + Firestore vector store.

Prerequisites:
  pip install "pyrag[openai]" "pyrag[firestore]"
  Set OPENAI_API_KEY and GCP_PROJECT in .env or environment.
  Create a GCP project with Firestore in Native mode.
  Create the required vector index (see docs/stores.md).
  Configure credentials:
    export GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json
    # or use Application Default Credentials (gcloud auth application-default login)

Run: python examples/openai_firestore.py
"""
import asyncio
import os

from dotenv import load_dotenv
from google.cloud.firestore import AsyncClient

from pyrag import Document, rag
from pyrag.embeddings import OpenAIEmbedder
from pyrag.generators import OpenAIGenerator
from pyrag.stores import FirestoreVectorStore

load_dotenv()


async def main() -> None:
    api_key = os.environ["OPENAI_API_KEY"]
    gcp_project = os.environ["GCP_PROJECT"]

    fs_client = AsyncClient(project=gcp_project)
    store = FirestoreVectorStore(
        client=fs_client,
        collection="vectors",
        embedding_field="embedding",
        distance_result_field="distance",
    )

    sdk = rag(
        embedder=OpenAIEmbedder(api_key=api_key),
        store=store,
        generator=OpenAIGenerator(api_key=api_key),
    )

    await sdk.ingest([
        Document(content="RAG combines retrieval with language generation."),
        Document(content="Firestore is a scalable NoSQL document database."),
    ])

    result = await sdk.query("What is RAG?", top_k=3)
    print("Query results:")
    for chunk in result.results:
        print(f"  score={chunk.score:.4f}  content={chunk.content!r}")

    answer = await sdk.generate("Explain RAG in one sentence.")
    print(f"\nGenerated answer: {answer.answer}")


if __name__ == "__main__":
    asyncio.run(main())
