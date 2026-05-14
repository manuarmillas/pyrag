"""openai_pgvector.py — OpenAI embedder + PostgreSQL pgvector store.

Prerequisites:
  pip install "ezrag[openai]" "ezrag[pgvector]"

  Environment variables (set in .env or shell):
    DATABASE_URL  — asyncpg DSN, e.g. postgresql://user:pass@localhost/mydb
    OPENAI_API_KEY — your OpenAI API key

  PostgreSQL setup (run once against your database):
    CREATE EXTENSION IF NOT EXISTS vector;

    CREATE TABLE vectors (
        id           text PRIMARY KEY,
        embedding    vector(1536),   -- 1536 dims for text-embedding-3-small/ada-002
        content      text      NOT NULL,
        metadata     jsonb     NOT NULL DEFAULT '{}',
        document_id  text      NOT NULL,
        chunk_index  integer   NOT NULL,
        namespace    text
    );

    -- Recommended cosine-similarity index
    CREATE INDEX ON vectors
        USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

  The adapter NEVER runs DDL — the extension and table must exist before first use.
  See docs/stores.md for the full schema reference.

Run: python examples/openai_pgvector.py
"""
import asyncio
import os

import asyncpg  # type: ignore[import]
from dotenv import load_dotenv

from ezrag import Document, rag
from ezrag.embeddings import OpenAIEmbedder
from ezrag.generators import OpenAIGenerator
from ezrag.stores import PgVectorStore

load_dotenv()


async def main() -> None:
    database_url = os.environ["DATABASE_URL"]
    api_key = os.environ["OPENAI_API_KEY"]

    # Create an asyncpg connection pool — shared across ingest + query calls.
    pool = await asyncpg.create_pool(dsn=database_url)

    try:
        store = PgVectorStore(pool=pool)

        sdk = rag(
            embedder=OpenAIEmbedder(api_key=api_key),
            store=store,
            generator=OpenAIGenerator(api_key=api_key),
        )

        await sdk.ingest([
            Document(content="RAG combines retrieval with language generation."),
            Document(content="pgvector adds vector similarity search to PostgreSQL."),
            Document(content="OpenAI provides powerful embedding and chat models."),
        ])

        result = await sdk.query("What is RAG?", top_k=3)
        print("Query results:")
        for chunk in result.results:
            print(f"  score={chunk.score:.4f}  content={chunk.content!r}")

        answer = await sdk.generate("Explain RAG in one sentence.")
        print(f"\nGenerated answer: {answer.answer}")

    finally:
        await pool.close()


if __name__ == "__main__":
    asyncio.run(main())
