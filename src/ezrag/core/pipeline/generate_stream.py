"""GenerateStreamPipeline: orchestrates retrieval and streaming generation."""
from __future__ import annotations

import uuid
from typing import Any, AsyncIterator

from ezrag.core.errors import GenerationError, PipelineError
from ezrag.core.pipeline.retrieval import retrieve_context
from ezrag.core.ports.embeddings import EmbeddingPort
from ezrag.core.ports.events import EventContext, EventEmitter, EventSink, NoopEventSink, SafeEventSink
from ezrag.core.ports.reranker import RerankerPort
from ezrag.core.ports.vector_store import VectorStorePort
from ezrag.core.validation import validate_query, validate_top_k


class GenerateStreamPipeline:
    def __init__(
        self,
        embedder: EmbeddingPort,
        store: VectorStorePort[Any],
        event_sink: EventSink | None = None,
        reranker: RerankerPort | None = None,
        generator: Any | None = None,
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
    ) -> AsyncIterator[str]:
        validate_query(text)
        validate_top_k(top_k)

        if self._generator is None:
            raise PipelineError(
                "No generator configured. Provide a StreamingGeneratorPort to use generate_stream()."
            )

        if not hasattr(self._generator, "generate_stream") or not callable(
            self._generator.generate_stream
        ):
            raise PipelineError(
                "Streaming generation is not supported by the configured generator."
            )

        ctx = EventContext(correlation_id=str(uuid.uuid4()), pipeline="generate_stream")
        safe_sink = SafeEventSink(self._events)
        emitter = EventEmitter(sink=safe_sink, context=ctx)

        sources = await retrieve_context(
            embedder=self._embedder,
            store=self._store,
            reranker=self._reranker,
            text=text,
            top_k=top_k,
            namespace=namespace,
            event_sink=safe_sink,
            event_context=ctx,
        )

        context = [s.content for s in sources]

        return self._stream(text, context, sources, namespace, emitter, ctx)

    async def _stream(
        self,
        text: str,
        context: list[str],
        sources: list[Any],
        namespace: str | None,
        emitter: EventEmitter,
        ctx: EventContext,
    ) -> AsyncIterator[str]:
        assert self._generator is not None  # guarded by run() before calling _stream
        await emitter.emit(
            "generate.stream.started",
            payload={"source_count": len(sources), "namespace": namespace},
        )

        token_count = 0
        try:
            async for token in self._generator.generate_stream(text, context):
                token_count += 1
                if ctx.emit_stream_tokens:
                    await emitter.emit(
                        "generate.stream.token",
                        payload={"token_index": token_count},
                    )
                yield token
        except Exception as exc:
            raise GenerationError(str(exc)) from exc

        await emitter.emit(
            "generate.stream.completed",
            payload={"source_count": len(sources), "token_count": token_count, "namespace": namespace},
        )
