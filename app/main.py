import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import RedisError

from . import core


def setup_tracing() -> TracerProvider | None:
    """Export spans only when an OTLP endpoint is configured (the exporter reads it)."""
    if not os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return None
    name = os.getenv("OTEL_SERVICE_NAME", "urban-perception-service")
    provider = TracerProvider(resource=Resource.create({"service.name": name}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    return provider


@asynccontextmanager
async def lifespan(app: FastAPI):
    url = os.getenv("REDIS_URL")
    app.state.cache = (
        Redis.from_url(
            url, socket_timeout=0.2, socket_connect_timeout=0.2, retry=Retry(NoBackoff(), 0)
        )
        if url
        else None
    )
    app.state.backend = core.FixtureBackend()
    yield
    if app.state.cache is not None:
        await app.state.cache.aclose()
    if tracing is not None:
        tracing.force_flush()


tracing = setup_tracing()
app = FastAPI(title="Urban Perception Service", version="0.1.0", lifespan=lifespan)
if tracing is not None:
    FastAPIInstrumentor.instrument_app(app, excluded_urls="healthz,readyz")


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


@app.get("/readyz")
async def readyz(request: Request):
    """Always ready: the cache is optional, so its state is reported, not required."""
    cache = request.app.state.cache
    state = "disabled"
    if cache is not None:
        try:
            await cache.ping()
            state = "ok"
        except (RedisError, OSError):
            state = "down"
    return {"status": "ok", "cache": state}


@app.post("/v1/infer", response_model=core.InferResponse)
async def infer(body: core.InferRequest, request: Request):
    try:
        return await core.infer(body.frame_id, request.app.state.backend, request.app.state.cache)
    except core.UnknownFrame:
        raise HTTPException(404, "unknown fixture frame_id") from None


@app.post("/v1/counts")
async def counts(body: core.CountsRequest):
    # Stateless: the caller sends observations, nothing is stored.
    return {
        "window_s": body.window_s,
        "windows": core.aggregate(body.window_s, body.observations),
    }
