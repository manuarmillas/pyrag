"""openai_memory.py — OpenAI embedder + in-memory store.

Prerequisites:
  pip install "pyrag[openai]"
  Set OPENAI_API_KEY in .env or environment.

Run: python examples/openai_memory.py
"""
import asyncio
import os

from dotenv import load_dotenv

from pyrag import Document, rag
from pyrag.embeddings import OpenAIEmbedder
from pyrag.generators import OpenAIGenerator
from pyrag.stores import InMemoryVectorStore

load_dotenv()


async def main() -> None:
    api_key = os.environ["OPENAI_API_KEY"]

    sdk = rag(
        embedder=OpenAIEmbedder(api_key=api_key),
        store=InMemoryVectorStore(),
        generator=OpenAIGenerator(api_key=api_key),
    )

    await sdk.ingest([
        Document(content="RAG combines retrieval with language generation."),
        Document(content="OpenAI provides powerful embedding and chat models."),
    ])

    result = await sdk.query("What is RAG?", top_k=3)
    print("Query results:")
    for chunk in result.results:
        print(f"  score={chunk.score:.4f}  content={chunk.content!r}")

    answer = await sdk.generate("Explain RAG in one sentence.")
    print(f"\nGenerated answer: {answer.answer}")


if __name__ == "__main__":
    asyncio.run(main())
