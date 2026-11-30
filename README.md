# Urban Perception Service

Scaffold: a small vehicle-counting API with **synthetic fixture inference**, plus two Kaggle
notebooks that are **prepared but have never been run**.

## Status

| Part | State |
|---|---|
| API, Redis cache logic, retry and fallback, window counts | Unit-tested with synthetic fixtures and a fake Redis (local and CI) |
| Docker Compose with real Redis, spans in Jaeger, Helm install on kind | Checked by CI only |
| Notebook structure, pins, reassociation and zone-count code | Static checks and synthetic unit tests |
| Dependency installation on Kaggle, any GPU code, model or dataset download | **Never run** |
| Detection, tracking, counting or latency results | **None exist** |

There is no real model in the service, no authentication, and no published image.

## API

| Method and path | Purpose |
|---|---|
| `GET /healthz`, `GET /readyz` | Liveness; readiness plus cache state (`ok`, `down`, `disabled`) |
| `POST /v1/infer` `{"frame_id": "frame-0001"}` | Fixture detections (`frame-0001`, `frame-0002`, `frame-empty`) |
| `POST /v1/counts` `{"window_s": 5, "observations": [...]}` | Unique vehicles per window, zone and class |

An observation is `{"t_s": 1.2, "zone": "left", "track_id": 3, "vehicle_class": "car"}`.

- Each inference attempt has a 1 s timeout, with 2 retries and exponential backoff. If all fail,
  the reply is empty with `source: "fallback"` and `degraded: true`, and it is not cached.
  **An empty degraded reply does not mean "no vehicles".**
- An unknown frame is a 404 and is not retried.
- Redis is optional and fails open (200 ms socket timeouts). Cached entries live 60 s.
- Counts are stateless, at most 10,000 observations per request. Windows are tumbling and
  relative to the video start. A vehicle seen in two zones or windows counts once in each.
- Vehicles only (car, motorcycle, bus, truck). No person detection or identity.

## Run locally

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest && ruff check . && ruff format --check .
uvicorn app.main:app                              # no Redis or tracing needed
```

With Docker (pulls Python, Redis and Jaeger images, so check free disk first):

```bash
docker compose up --build --wait
python scripts/smoke.py          # stops the redis service as its last test
docker compose down --volumes
```

While the stack is up the Jaeger UI is at http://127.0.0.1:16686. For Helm, build the image, load
it into your cluster, then run `helm install ups chart/urban-perception-service`. Set
`otlpEndpoint` to send traces; the chart does not install Jaeger.

Dependencies are locked: edit a `.in` file and recompile with `uv pip compile` (service files use
`--universal --python-version 3.11`). For notebook locks, target Linux and Python 3.10, then copy
the new lock into the notebook's `requirements.lock` cell; the tests check they match.

## Kaggle runbook (owner, manual)

Nothing in this repository submits, schedules or pays for anything. The notebooks run only when
you run them.

### Common steps

1. Use a phone-verified Kaggle account (needed for free GPU and internet). Check the remaining
   free weekly GPU quota in your account settings.
2. Download the notebook file from this repository, then in Kaggle create a new notebook and use
   **File → Import Notebook** to upload it.
3. In the notebook settings: Accelerator **GPU T4 x2**, Internet **On**. P100 is untested. Do not
   add a schedule. Only GPU 0 is used.
4. **Run All** in an interactive session. *Save Version → Save & Run All* is optional and spends
   GPU quota on a second run.
5. When it finishes or fails, run the **last cell (export)**, then download
   `/kaggle/working/<task>_outputs.zip` from the **Output** panel *before* the session ends.
6. Stop the session to stop using quota.

### Notebook 1: PointPillars on nuScenes mini

File: [`notebooks/01_pointpillars_nuscenes_mini.ipynb`](notebooks/01_pointpillars_nuscenes_mini.ipynb)

**Data prerequisite (pick one).** No public Kaggle dataset slug is given on purpose: third-party
mirrors were not checked for licence or content.

- Preferred: register at https://www.nuscenes.org, accept the
  [terms of use](https://www.nuscenes.org/terms-of-use) (non-commercial), download **Mini**
  (`v1.0-mini.tgz`, about 4.2 GB), upload it as a **private** Kaggle dataset (suggested name
  `nuscenes-v1-0-mini`) and attach it with **Add Input**. Archive or extracted folder both work.
- Or, after accepting the same terms, set `ACCEPT_NUSCENES_TERMS = True` in the first code cell.
  The notebook then downloads the official archive into scratch space.

**Cells:** all, in order: config, helpers, GPU and disk check, lock file, install, checkpoint,
data, split, evaluate, benchmark, summarize, export.

**Pins:** MMDetection3D v1.4.0 (`fe25f7a`), mmcv 2.1.0, torch 2.1.0 (CUDA 12.1), full
[lock](notebooks/requirements-pointpillars.lock). Checkpoint
`hv_pointpillars_fpn_sbn-all_4x8_2x_nus-3d_20210826_104936-fca299c1.pth` (about 25 MB), hash
prefix verified at run time.

**Expected outputs** in `/kaggle/working/outputs/pointpillars/`:

| File | Content |
|---|---|
| `metrics.json` | mAP, NDS, TP errors, per-class AP, metric definition, sample size, caveat |
| `split.json` | Scenes, sample tokens and hash, ground-truth box counts, overlap guard |
| `config.json` | Model config, commit, hashes, seed, GPU |
| `timings.json` | Latency definition and percentiles, per-stage seconds |
| `nusc_eval/pred_instances_3d/metrics_summary.json`, `results_nusc.json` | Raw devkit output |
| `run_status.json`, `logs/`, `pip_freeze.txt` | Stage status, errors, installed versions |

**Split:** `mini_val` (2 scenes), from the official val split; the notebook stops if it overlaps
official train. Report numbers as "nuScenes mini_val, N samples". They are very noisy and not
comparable with published full-val mAP/NDS.

### Notebook 2: YOLO + ByteTrack zone counts

File: [`notebooks/02_yolo_bytetrack_zones.ipynb`](notebooks/02_yolo_bytetrack_zones.ipynb)

**Input:** nothing to attach. It downloads
[`car-detection.mp4`](https://github.com/intel-iot-devkit/sample-videos) (CC BY 4.0, pinned commit
and hash) and Ultralytics `yolo11n.pt` (**AGPL-3.0**; size checked, SHA-256 recorded, not pinned).

**Cells:** all, in order. Then open `zones_preview.png`. The default left/right zones are
placeholders: edit `ZONES` and rerun from the config cell if they do not fit the road.
Watch `annotated.mp4` to spot wrong track joins.

**Pins:** ultralytics 8.3.40, lap 0.5.12, torch 2.4.1 (CUDA 12.1), full
[lock](notebooks/requirements-tracking.lock).

**Expected outputs** in `/kaggle/working/outputs/tracking/`: `tracks.csv`, `reassociation.json`,
`zone_counts.json`, `counts_request.json` (can be posted to `/v1/counts` if it has at most 10,000
observations), `metrics.json` (descriptive only, **no accuracy**), `config.json`, `timings.json`,
`zones_preview.png`, `annotated.mp4`, `bytetrack.yaml`, `ATTRIBUTION.txt`, `run_status.json`,
`logs/`, `pip_freeze.txt`.

### Recording a failure

1. Run the export cell. It lists failed stages and missing outputs and still builds the zip.
2. Keep the zip. `run_status.json` holds the stage and traceback, `logs/<stage>.log` the output.
3. If the kernel died (for example out of memory) and the export cell cannot run, copy the last
   cell output and the session's error message.
4. Open a GitHub issue with the date, accelerator, notebook commit SHA, failed stage and exact
   error. Check logs for personal data first. Do not fill in numbers for stages that did not run.
   `run_status.json` keeps earlier attempts if you rerun in the same session.

## Limitations

- The Kaggle environment is untested: the lock files resolve for Linux and Python 3.10, but
  installation, wheel compatibility, dataset layout, disk needs and run time are unverified.
- Reassociation is greedy constant-velocity matching within one video. It can miss or wrongly
  join tracks, and nothing measures how often.
- Retry and fallback are exercised by unit tests with fake backends, not by a real model server.
- The API has no auth, rate limit or body-size limit before JSON parsing. Keep it local.
- Container base images and CI actions are pinned by tag, not digest.
- No licence file has been chosen for this repository. Third-party code, data and weights keep
  their own licences.
