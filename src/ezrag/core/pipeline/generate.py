"""GeneratePipeline: orchestrates retrieval and generation."""
from __future__ import annotations

import uuid
from typing import Any

from ezrag.core.errors import GenerationError, PipelineError
from ezrag.core.models import GenerateResult
from ezrag.core.pipeline.retrieval import retrieve_context
from ezrag.core.ports.embeddings import EmbeddingPort
from ezrag.core.ports.events import EventContext, EventEmitter, EventSink, NoopEventSink
from ezrag.core.ports.generator import GeneratorPort
from ezrag.core.ports.reranker import RerankerPort
from ezrag.core.ports.vector_store import VectorStorePort
from ezrag.core.validation import validate_query, validate_top_k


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

        ctx = EventContext(correlation_id=str(uuid.uuid4()), pipeline="generate")
        emitter = EventEmitter(sink=self._events, context=ctx)

        await emitter.emit(
            "generate.started",
            payload={"text_length": len(text), "top_k": top_k, "namespace": namespace},
        )

        sources = await retrieve_context(
            embedder=self._embedder,
            store=self._store,
            reranker=self._reranker,
            text=text,
            top_k=top_k,
            namespace=namespace,
            event_sink=self._events,
            event_context=ctx,
        )

        context = [s.content for s in sources]

        try:
            answer = await self._generator.generate(text, context)
        except Exception as exc:
            await emitter.emit("generate.failed", error=str(exc))
            raise GenerationError(str(exc)) from exc

        await emitter.emit(
            "generate.completed",
            payload={"result_count": len(sources), "answer_length": len(answer), "namespace": namespace},
        )

        return GenerateResult(query=text, answer=answer, sources=sources, namespace=namespace)
