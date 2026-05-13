"""GeneratePipeline: orchestrates retrieval and generation."""
from __future__ import annotations

from typing import Any

from pyrag.core.errors import GenerationError, PipelineError
from pyrag.core.models import GenerateResult
from pyrag.core.pipeline.retrieval import retrieve_context
from pyrag.core.ports.embeddings import EmbeddingPort
from pyrag.core.ports.events import EventSink, NoopEventSink
from pyrag.core.ports.generator import GeneratorPort
from pyrag.core.ports.reranker import RerankerPort
from pyrag.core.ports.vector_store import VectorStorePort
from pyrag.core.validation import validate_query, validate_top_k


class GeneratePipeline:
    def __init__(
        self,
        embedder: EmbeddingPort,
        store: VectorStorePort[Any],
        event_sink: EventSink | None = None,
        reranker: RerankerPort | None = None,
        generator: GeneratorPort | None = None,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._events: EventSink = event_sink or NoopEventSink()
        self._reranker = reranker
        self._generator = generator

    async def run(
        self,
        text: str,
        top_k: int = 5,
        namespace: str | None = None,
    ) -> GenerateResult[Any]:
        validate_query(text)
        validate_top_k(top_k)

        if self._generator is None:
            raise PipelineError("No generator configured. Provide a GeneratorPort to use generate().")

        await self._events.emit("generate.started", {"text": text, "top_k": top_k, "namespace": namespace})

        sources = await retrieve_context(
            embedder=self._embedder,
            store=self._store,
            reranker=self._reranker,
            text=text,
            top_k=top_k,
            namespace=namespace,
        )

        context = [s.content for s in sources]

        try:
            answer = await self._generator.generate(text, context)
        except Exception as exc:
            raise GenerationError(str(exc)) from exc

        await self._events.emit(
            "generate.completed",
            {"result_count": len(sources), "answer_length": len(answer), "namespace": namespace},
        )

        return GenerateResult(query=text, answer=answer, sources=sources, namespace=namespace)
