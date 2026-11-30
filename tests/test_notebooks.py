"""Static checks of the Kaggle notebooks. No GPU cell is ever executed here.

The only code run is the stdlib-only reassoc.py cell, on synthetic boxes.
"""

import ast
import json
from pathlib import Path

import nbformat
import pytest

from app.core import CountsRequest, aggregate

NOTEBOOKS = Path(__file__).parents[1] / "notebooks"
MANIFEST = json.loads((NOTEBOOKS / "manifest.json").read_text(encoding="utf-8"))["notebooks"]


def load(entry):
    return nbformat.read(NOTEBOOKS / entry["path"], as_version=4)


def code_cells(nb):
    return [c.source for c in nb.cells if c.cell_type == "code"]


def written_files(nb):
    """{file name: body} for every %%writefile cell."""
    files = {}
    for source in code_cells(nb):
        if source.startswith("%%writefile "):
            header, body = source.split("\n", 1)
            files[header.split("/")[-1]] = body
    return files


def test_manifest_lists_every_notebook():
    assert sorted(e["path"] for e in MANIFEST) == sorted(p.name for p in NOTEBOOKS.glob("*.ipynb"))


@pytest.mark.parametrize("entry", MANIFEST, ids=lambda e: e["task"])
def test_valid_unexecuted_and_parses(entry):
    nb = load(entry)
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == "code":
            assert cell.outputs == [] and cell.execution_count is None
    for source in code_cells(nb):
        if source.startswith("%%writefile "):
            header, source = source.split("\n", 1)
            assert f"/outputs/{entry['task']}/" in header
            if header.endswith(".lock"):
                continue
        ast.parse(source)  # no shell or line magics outside %%writefile headers


@pytest.mark.parametrize("entry", MANIFEST, ids=lambda e: e["task"])
def test_lock_pins_and_outputs_match(entry):
    nb = load(entry)
    text = "\n".join(code_cells(nb))
    lock = (NOTEBOOKS / entry["lock"]).read_text(encoding="utf-8")
    assert written_files(nb)["requirements.lock"].strip() == lock.strip()
    requirements = [line for line in lock.splitlines() if line.strip()]
    assert all("==" in line for line in requirements), "unpinned dependency"
    wanted = (NOTEBOOKS / entry["lock"].replace(".lock", ".in")).read_text(encoding="utf-8")
    for line in wanted.splitlines():
        if line and not line.startswith("#"):
            assert line in requirements, f"lock is stale for {line}"
    assert any(line.startswith("nvidia-cuda-runtime-cu12==") for line in requirements)
    # URL pins may be split across adjacent string literals: compare the joined constants.
    constants = "".join(
        node.value
        for source in code_cells(nb)
        if not source.startswith("%%")
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    )
    for pin in entry["pins"]:
        assert pin in constants, pin
    expected = next(
        ast.literal_eval(node.value)
        for source in code_cells(nb)
        if source.startswith("TASK = ")
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign) and node.targets[0].id == "EXPECTED"
    )
    assert expected == entry["outputs"]
    for name in expected:
        assert text.count(name.rsplit("/", 1)[-1]) >= 1


@pytest.fixture(scope="module")
def reassoc():
    entry = next(e for e in MANIFEST if e["task"] == "tracking")
    namespace = {}
    exec(compile(written_files(load(entry))["reassoc.py"], "reassoc.py", "exec"), namespace)
    return namespace


def box(frame, track_id, x, cls="car", y=50):
    return {
        "frame": frame,
        "t_s": frame / 10,
        "track_id": track_id,
        "vehicle_class": cls,
        "x1": x,
        "y1": y,
        "x2": x + 20,
        "y2": y + 20,
    }


def test_reassociates_broken_track(reassoc):
    rows = [box(f, 1, 10 * f) for f in range(5)] + [box(f, 2, 10 * f) for f in range(8, 11)]
    linked, merges = reassoc["reassociate"](rows, max_gap_frames=10, max_dist=1.0)
    assert {r["vehicle_id"] for r in linked} == {1}
    assert [(m["track_id"], m["vehicle_id"], m["gap_frames"]) for m in merges] == [(2, 1, 4)]


@pytest.mark.parametrize(
    "second",
    [
        [box(f, 2, 10 * f) for f in range(30, 33)],  # gap too long
        [box(f, 2, 10 * f, cls="bus") for f in range(8, 11)],  # other class
        [box(f, 2, 400) for f in range(8, 11)],  # too far away
        [box(f, 2, 10 * f) for f in range(2, 11)],  # coexists with track 1
    ],
    ids=["gap", "class", "distance", "overlap"],
)
def test_does_not_merge(reassoc, second):
    rows = [box(f, 1, 10 * f) for f in range(5)] + second
    linked, merges = reassoc["reassociate"](rows, max_gap_frames=10, max_dist=1.0)
    assert merges == [] and {r["vehicle_id"] for r in linked} == {1, 2}


def test_zone_counts_agree_with_service(reassoc):
    zones = {
        "left": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]],
        "right": [[0.5, 0], [1, 0], [1, 1], [0.5, 1]],
    }
    rows = [box(f, 1, 2 * f) for f in range(60)]  # crosses x=100 within the second window
    rows.append(box(3, 2, 180, y=80))  # bottom edge touches the image border
    linked, _ = reassoc["reassociate"](rows, max_gap_frames=10, max_dist=1.0)
    windows, request = reassoc["zone_counts"](linked, zones, 200, 100, 5)
    got = [(w["start_s"], w["zone"], w["unique_vehicles"]) for w in windows]
    assert got == [(0, "left", 1), (0, "right", 2), (5, "right", 1)]
    body = CountsRequest.model_validate(request)
    assert [w.model_dump() for w in aggregate(body.window_s, body.observations)] == windows
