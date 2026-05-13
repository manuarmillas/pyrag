"""local_memory.py — Zero-service RAG example using local defaults.

No API keys or external services required.
Run: python examples/local_memory.py
"""
import asyncio

from dotenv import load_dotenv

from pyrag import Document, rag

load_dotenv()


async def main() -> None:
    # rag() defaults: LocalEmbedder + InMemoryVectorStore
    sdk = rag()

    await sdk.ingest([
        Document(content="The sky is blue and the sun is bright."),
        Document(content="RAG combines retrieval with language generation."),
        Document(content="Python is a popular programming language."),
    ])

    result = await sdk.query("sky", top_k=3)
    print("Query results:")
    for chunk in result.results:
        print(f"  score={chunk.score:.4f}  content={chunk.content!r}")


if __name__ == "__main__":
    asyncio.run(main())
