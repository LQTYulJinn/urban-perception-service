"""End-to-end check of the running compose stack. Stops the redis service at the end."""

import json
import subprocess
import time
import urllib.request

API = "http://127.0.0.1:8000"
JAEGER = "http://127.0.0.1:16686/api/traces?service=urban-perception-service&limit=50"


def call(url, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


def infer():
    return call(f"{API}/v1/infer", {"frame_id": "frame-0001"})


assert call(f"{API}/readyz") == {"status": "ok", "cache": "ok"}
first, second = infer(), infer()
assert (first["source"], second["source"]) == ("fixture", "cache"), (first, second)
counts = call(
    f"{API}/v1/counts",
    {
        "window_s": 5,
        "observations": [{"t_s": 1, "zone": "left", "track_id": 1, "vehicle_class": "car"}],
    },
)
assert counts["windows"][0]["unique_vehicles"] == 1

wanted = {"cache.get", "cache.set", "inference.attempt"}
names = set()
for _ in range(30):
    try:
        traces = call(JAEGER)["data"]
        names = {span["operationName"] for trace in traces for span in trace["spans"]}
    except OSError as exc:  # Jaeger may still be starting
        print("jaeger not ready:", exc)
    if wanted <= names:
        break
    time.sleep(1)
assert wanted <= names, f"spans missing in Jaeger: {wanted - names}; got {names}"
print("jaeger spans:", sorted(names))

subprocess.run(["docker", "compose", "stop", "redis"], check=True)
degraded = infer()
assert degraded["source"] == "fixture" and not degraded["degraded"], degraded
assert call(f"{API}/readyz") == {"status": "ok", "cache": "down"}
print("smoke ok")
