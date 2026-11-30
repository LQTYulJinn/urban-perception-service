"""Schemas, window aggregation, and the cache -> retry -> fallback inference path."""

import asyncio
import json
import logging
import math
from collections import defaultdict
from pathlib import Path
from typing import Literal

from opentelemetry import trace
from pydantic import BaseModel, ConfigDict, Field
from redis.exceptions import RedisError

log = logging.getLogger(__name__)
tracer = trace.get_tracer("urban-perception")

# Vehicles only. There is deliberately no person class and no cross-source identity.
VehicleClass = Literal["car", "motorcycle", "bus", "truck"]
FIXTURES = Path(__file__).parent / "fixtures" / "detections.json"


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Observation(Strict):
    t_s: float = Field(ge=0, description="Seconds from the start of the source video")
    zone: str = Field(min_length=1, max_length=64)
    track_id: int = Field(ge=0, description="Same-video track id, meaningless elsewhere")
    vehicle_class: VehicleClass


class CountsRequest(Strict):
    window_s: int = Field(ge=1, le=3600)
    observations: list[Observation] = Field(max_length=10_000)


class WindowCount(Strict):
    start_s: int
    zone: str
    vehicle_class: VehicleClass
    unique_vehicles: int


class Detection(Strict):
    track_id: int = Field(ge=0)
    vehicle_class: VehicleClass
    confidence: float = Field(ge=0, le=1)
    zone: str
    bbox_xyxy: tuple[float, float, float, float]


class InferRequest(Strict):
    frame_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")


class InferResponse(Strict):
    frame_id: str
    source: Literal["fixture", "cache", "fallback"]
    degraded: bool
    attempts: int
    detections: list[Detection]


def aggregate(window_s: int, observations: list[Observation]) -> list[WindowCount]:
    """Unique track ids per (tumbling window, zone, class)."""
    seen: dict[tuple[int, str, str], set[int]] = defaultdict(set)
    for o in observations:
        start = math.floor(o.t_s / window_s) * window_s
        seen[start, o.zone, o.vehicle_class].add(o.track_id)
    return [
        WindowCount(start_s=s, zone=z, vehicle_class=c, unique_vehicles=len(ids))
        for (s, z, c), ids in sorted(seen.items())
    ]


class UnknownFrame(Exception):
    """Permanent error: never retried, never masked by the fallback."""


class FixtureBackend:
    """Synthetic detections from a JSON file. No model is loaded."""

    def __init__(self, path: Path = FIXTURES):
        self.frames = json.loads(path.read_text(encoding="utf-8"))["frames"]

    async def __call__(self, frame_id: str) -> list[Detection]:
        if frame_id not in self.frames:
            raise UnknownFrame(frame_id)
        return [Detection.model_validate(d) for d in self.frames[frame_id]]


async def infer(
    frame_id: str,
    backend,
    cache,
    *,
    timeout_s: float = 1.0,
    retries: int = 2,
    backoff_s: float = 0.05,
    ttl_s: int = 60,
) -> InferResponse:
    key = f"ups:v1:infer:{frame_id}"
    if cache is not None:
        with tracer.start_as_current_span("cache.get") as span:
            try:
                hit = await cache.get(key)
                span.set_attribute("cache.hit", hit is not None)
                if hit is not None:
                    cached = InferResponse.model_validate_json(hit)
                    return cached.model_copy(update={"source": "cache", "attempts": 0})
            except (RedisError, OSError, ValueError) as exc:  # fail open
                span.record_exception(exc)
                log.warning("cache read failed: %s", type(exc).__name__)

    attempts = 1 + retries
    for attempt in range(1, attempts + 1):
        with tracer.start_as_current_span("inference.attempt") as span:
            span.set_attribute("inference.attempt", attempt)
            try:
                detections = await asyncio.wait_for(backend(frame_id), timeout_s)
                break
            except UnknownFrame:
                raise
            except Exception as exc:  # any backend failure is retryable, then degrades
                span.record_exception(exc)
                log.warning("inference attempt %d failed: %s", attempt, type(exc).__name__)
        if attempt < attempts:
            await asyncio.sleep(backoff_s * 2 ** (attempt - 1))
    else:
        # Degraded answers are marked and never cached.
        return InferResponse(
            frame_id=frame_id, source="fallback", degraded=True, attempts=attempts, detections=[]
        )

    result = InferResponse(
        frame_id=frame_id,
        source="fixture",
        degraded=False,
        attempts=attempt,
        detections=detections,
    )
    if cache is not None:
        with tracer.start_as_current_span("cache.set") as span:
            try:
                await cache.set(key, result.model_dump_json(), ex=ttl_s)
            except (RedisError, OSError) as exc:
                span.record_exception(exc)
                log.warning("cache write failed: %s", type(exc).__name__)
    return result
