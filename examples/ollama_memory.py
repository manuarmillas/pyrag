"""ollama_memory.py — Ollama embedder + in-memory store.

Prerequisites:
  pip install "pyrag[ollama]"
  Install Ollama: https://ollama.com/
  Start service: ollama serve
  Pull models:
    ollama pull nomic-embed-text
    ollama pull llama3.2

Run: python examples/ollama_memory.py
"""
import asyncio

from dotenv import load_dotenv

from pyrag import Document, rag
from pyrag.embeddings import OllamaEmbedder
from pyrag.generators import OllamaGenerator
from pyrag.stores import InMemoryVectorStore

load_dotenv()


async def main() -> None:
    sdk = rag(
        embedder=OllamaEmbedder(model="nomic-embed-text"),
        store=InMemoryVectorStore(),
        generator=OllamaGenerator(model="llama3.2"),
    )

    await sdk.ingest([
        Document(content="The sky is blue and the sun is bright."),
        Document(content="RAG combines retrieval with language generation."),
    ])

    result = await sdk.query("sky", top_k=3)
    print("Query results:")
    for chunk in result.results:
        print(f"  score={chunk.score:.4f}  content={chunk.content!r}")

    answer = await sdk.generate("Explain RAG briefly.")
    print(f"\nGenerated answer: {answer.answer}")


if __name__ == "__main__":
    asyncio.run(main())
