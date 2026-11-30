import asyncio

import pytest
from fakeredis import FakeAsyncRedis
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

from app import core
from app.main import app


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)
    with TestClient(app) as c:
        yield c


def obs(t, track, zone="left", cls="car"):
    return {"t_s": t, "zone": zone, "track_id": track, "vehicle_class": cls}


def test_health_and_disabled_cache(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").json() == {"status": "ok", "cache": "disabled"}


def test_infer_fixture_then_cache(client):
    app.state.cache = FakeAsyncRedis()
    first = client.post("/v1/infer", json={"frame_id": "frame-0001"}).json()
    second = client.post("/v1/infer", json={"frame_id": "frame-0001"}).json()
    assert (first["source"], first["attempts"], len(first["detections"])) == ("fixture", 1, 2)
    assert (second["source"], second["attempts"]) == ("cache", 0)
    assert second["detections"] == first["detections"]


def test_unknown_and_invalid_frames(client):
    assert client.post("/v1/infer", json={"frame_id": "nope"}).status_code == 404
    assert client.post("/v1/infer", json={"frame_id": "../x"}).status_code == 422


class Broken:
    async def get(self, *_):
        raise RedisConnectionError("down")

    async def set(self, *_, **__):
        raise RedisConnectionError("down")

    async def ping(self):
        raise RedisConnectionError("down")

    async def aclose(self):
        pass


def test_redis_down_fails_open(client):
    app.state.cache = Broken()
    r = client.post("/v1/infer", json={"frame_id": "frame-0002"})
    assert r.status_code == 200 and r.json()["source"] == "fixture"
    assert client.get("/readyz").json()["cache"] == "down"


def flaky(failures):
    """Backend that fails `failures` times, then delegates to the fixture."""
    calls = []
    real = core.FixtureBackend()

    async def backend(frame_id):
        calls.append(frame_id)
        if len(calls) <= failures:
            raise ConnectionError("transient")
        return await real(frame_id)

    return backend, calls


def run(backend, cache=None, **kw):
    return asyncio.run(core.infer("frame-0001", backend, cache, backoff_s=0, **kw))


def test_retry_recovers():
    backend, calls = flaky(2)
    r = run(backend)
    assert (r.source, r.attempts, len(calls)) == ("fixture", 3, 3)


def test_retry_is_bounded_and_fallback_is_not_cached():
    backend, calls = flaky(99)

    async def scenario():
        cache = FakeAsyncRedis()
        r = await core.infer("frame-0001", backend, cache, backoff_s=0)
        return r, await cache.keys()

    r, keys = asyncio.run(scenario())
    assert (r.source, r.degraded, r.detections) == ("fallback", True, [])
    assert len(calls) == 3 and keys == []


def test_timeout_falls_back():
    async def slow(_):
        await asyncio.sleep(1)

    r = run(slow, timeout_s=0.01, retries=1)
    assert (r.source, r.attempts) == ("fallback", 2)


def test_window_counts(client):
    body = {
        "window_s": 10,
        "observations": [
            obs(0, 1),
            obs(9.99, 1),  # same vehicle, same window: counted once
            obs(10, 1),  # next window
            obs(1, 2),
            obs(1, 3, zone="right", cls="bus"),
        ],
    }
    windows = client.post("/v1/counts", json=body).json()["windows"]
    got = [(w["start_s"], w["zone"], w["vehicle_class"], w["unique_vehicles"]) for w in windows]
    assert got == [(0, "left", "car", 2), (0, "right", "bus", 1), (10, "left", "car", 1)]


@pytest.mark.parametrize(
    "body",
    [
        {"window_s": 0, "observations": []},
        {"window_s": 10, "observations": [obs(0, 1, cls="person")]},
        {"window_s": 10, "observations": [obs(-1, 1)]},
        {"window_s": 10, "observations": [obs(0, 1)] * 10_001},
    ],
)
def test_counts_rejects_bad_input(client, body):
    assert client.post("/v1/counts", json=body).status_code == 422
