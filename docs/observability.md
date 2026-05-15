# Observability

`pyrag` emits structured telemetry events at key pipeline steps (ingest, query, generate).
**Persistence and dashboarding of those events are strictly your responsibility** — the library
never writes to a database, a log aggregator, or any external system on your behalf.

## The EventSink boundary

The contract is minimal: implement a class with a single async method and pass it to `rag()`.

```python
from ezrag import EventSink, RagEvent, rag

class MyEventSink:
    async def emit(self, event: RagEvent) -> None:
        # persist, log, or forward the event — your code, your infrastructure
        ...

sdk = rag(embedder=..., store=..., event_sink=MyEventSink())
```

`EventSink` is a `typing.Protocol` — no base class to inherit, no registration needed.
Your sink receives `RagEvent` instances with the following fields:

| Field | Type | Description |
|---|---|---|
| `name` | `str` | Event name, e.g. `"query.complete"` |
| `correlation_id` | `str` | UUID tying all events in one pipeline call |
| `pipeline` | `str` | Pipeline variant (`"rag"`, etc.) |
| `step` | `str \| None` | Pipeline step that emitted the event |
| `error` | `str \| None` | Error message if the step failed |
| `ts` | `float` | Unix timestamp (seconds) |
| `payload` | `dict` | Step-specific structured data |

## Integrator-owned persistence

The library wraps your sink in a `SafeEventSink` that swallows any exception your `emit()`
raises — a malfunctioning sink never breaks a user-facing pipeline call.

**Your sink, your infrastructure.** Common patterns:

- **PostgreSQL** — `asyncpg` pool, INSERT per event (see `examples/fastapi_postgres_sink.py`)
- **Firestore** — async Firestore client, one document per event (see `examples/fastapi_firestore_sink.py`)
- **Structured logging** — `structlog` or `logging`, no external dependency
- **Metrics** — increment counters in Prometheus, StatsD, etc.
- **Event streaming** — publish to Kafka, Pub/Sub, SQS, etc.

## FastAPI lifespan pattern

For web applications, initialise your sink's resources (connection pool, SDK client) inside a
FastAPI `@asynccontextmanager` lifespan and store the configured sink on `app.state`:

```python
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request

@asynccontextmanager
async def lifespan(app: FastAPI):
    # setup
    app.state.event_sink = MyEventSink(...)
    yield
    # teardown
    await app.state.event_sink.close()

app = FastAPI(lifespan=lifespan)

@app.post("/ask")
async def ask(request: Request):
    sdk = rag(..., event_sink=request.app.state.event_sink)
    return await sdk.generate(...)
```

## Prerequisites

The two FastAPI examples require packages that are **not** included in `pyrag` itself.
Install them in your application environment:

```bash
# Postgres example
pip install fastapi uvicorn asyncpg

# Firestore example
pip install fastapi uvicorn google-cloud-firestore
```

`pyproject.toml` for `pyrag` must remain unchanged — these are integrator prerequisites.
