"""HTTP API: validation, upload -> background job -> failure reporting, listing, deletion; storage, restart
recovery, re-runs, and the parts of the frontend that can be checked without a browser."""
import json
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from conftest import needs_pose_model, needs_reference
from pitchlab import jobs as jobs_mod, storage
from pitchlab.pipeline import Options
from test_render_video import make_clip

pytestmark = [needs_reference, needs_pose_model]


@pytest.fixture(scope="module")
def client():
    from pitchlab.server import app
    with TestClient(app) as c:
        yield c


def wait_terminal(client, aid, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        m = client.get(f"/api/analyses/{aid}").json()["meta"]
        if m["status"] in ("done", "failed"):
            return m
        time.sleep(0.5)
    raise AssertionError("analysis did not finish")


def test_health_and_reference(client):
    h = client.get("/api/health").json()
    assert h["reference"]["ok"] is True
    assert "full" in h["pose_models"]
    ref = client.get("/api/reference").json()
    assert ref["source"]["n_pitches"] == 411
    assert {m["key"] for m in ref["metrics"]} >= {"hip_shoulder_sep_fp", "stride_length"}


def test_rejects_wrong_type_and_bad_options(client, tmp_path):
    r = client.post("/api/analyses", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 415
    clip = make_clip(tmp_path / "c.mp4")
    r = client.post("/api/analyses", files={"file": ("c.mp4", clip.read_bytes(), "video/mp4")}, data={"throws": "X"})
    assert r.status_code == 422
    r = client.post("/api/analyses", files={"file": ("c.mp4", clip.read_bytes(), "video/mp4")}, data={"height_cm": "abc"})
    assert r.status_code == 422
    r = client.post("/api/analyses", files={"file": ("e.mp4", b"", "video/mp4")})
    assert r.status_code == 422


def test_clip_without_a_person_fails_cleanly(client, tmp_path):
    clip = make_clip(tmp_path / "c.mp4", n=60)
    r = client.post("/api/analyses", files={"file": ("nobody.mp4", clip.read_bytes(), "video/mp4")},
                    data={"label": "no person", "model": "lite"})
    assert r.status_code == 202
    aid = r.json()["id"]
    meta = wait_terminal(client, aid)
    assert meta["status"] == "failed"
    assert "no person" in meta["error"].lower()
    assert any(m["id"] == aid for m in client.get("/api/analyses").json())
    assert client.post(f"/api/analyses/{aid}/events", json={"fp": 3}).status_code == 409
    assert client.post(f"/api/analyses/{aid}/report").status_code == 409
    assert client.get(f"/api/analyses/{aid}/keyframes/evil.jpg").status_code == 404
    assert client.delete(f"/api/analyses/{aid}").status_code == 204
    assert client.get(f"/api/analyses/{aid}").status_code == 404


def test_unknown_and_malformed_ids(client):
    assert client.get("/api/analyses/0123456789ab").status_code == 404
    assert client.get("/api/analyses/..%2F..%2Fetc").status_code == 404
    assert client.get("/api/analyses/not-an-id/overlay.mp4").status_code == 404


def test_index_and_static(client):
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200


# ------------------------------------------------------------------ storage and recovery
def test_concurrent_writes_never_collide_or_leave_files(tmp_path):
    """Two edits at once shared result.json.tmp: one of them failed with HTTP 500."""
    p, errors = tmp_path / "result.json", []

    def write(k):
        try:
            for _ in range(15):
                storage.write_json(p, {"k": k, "pad": [k] * 500, "nan": float("nan")})
                got = storage.read_json(p)
                assert got["pad"] == [got["k"]] * 500 and got["nan"] is None
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
    threads = [threading.Thread(target=write, args=(k,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert [f.name for f in tmp_path.iterdir()] == ["result.json"]


class _Later:
    """A worker that only takes notes."""

    def __init__(self):
        self.ids = []

    def submit(self, fn, analysis_id):
        self.ids.append(analysis_id)


def _stored(q, status, **meta):
    aid, d = q.create("clip.mp4", ".mp4", Options().validate())
    (d / "input.mp4").write_bytes(b"0123")
    q._write_meta(aid, status=status, **({"size_bytes": 4} | meta))
    return aid


def test_restart_queues_stored_clips_again_and_skips_broken_folders(tmp_path):
    q = jobs_mod.Jobs(tmp_path, _Later())
    queued = _stored(q, "queued", created_utc="2026-01-02", phase="analyze")
    running = _stored(q, "running", created_utc="2026-01-01")
    stopped = _stored(q, "failed", created_utc="2026-01-03", interrupted=True, error=jobs_mod.INTERRUPTED)
    failed = _stored(q, "failed", error="no person")
    uploading = _stored(q, "uploading")
    cut_off = _stored(q, "queued", size_bytes=99)
    broken = _stored(q, "queued")
    (tmp_path / broken / "meta.json").write_text("")
    q.start()                                                    # raised JSONDecodeError on the empty file
    assert q._worker.ids == [running, queued, stopped]           # oldest upload first
    assert q.meta(queued)["status"] == "queued" and q.meta(queued)["phase"] == "analyze"
    assert q.meta(stopped)["error"] is None
    assert q.meta(failed)["error"] == "no person"
    assert q.meta(uploading)["error"] == jobs_mod.UPLOAD_INTERRUPTED
    assert q.meta(cut_off)["status"] == "failed"

    q._write_meta(running, status="running")                     # the clip brought the server down again
    q._worker.ids.clear()
    q.recover()
    assert q.meta(running)["status"] == "failed" and running not in q._worker.ids
    assert queued in q._worker.ids                               # one that only waited is not to blame
    q.submit(running)                                            # asked for by a person: a fresh count
    assert q.meta(running)["restarts"] == 0


# ------------------------------------------------------------------ edits, reports, re-runs
@pytest.fixture()
def finished(client, monkeypatch):
    """A stored result with just enough in it, and a recompute that only moves the event."""
    from pitchlab import server
    q = server.jobs
    aid = _stored(q, "done", summary={"analysis_version": q.current_version()})
    d = q.path(aid)
    storage.write_json(d / "result.json", {"analysis_version": q.current_version(), "events": {"fp": 10}, "computed_utc": "a"})

    def recompute(folder, opts, path, manual):
        r = storage.read_json(folder / "result.json") | {"events": {"fp": manual["fp"]}}
        storage.write_json(folder / "result.json", r)
        return r
    monkeypatch.setattr(server, "recompute_with_events", recompute)
    monkeypatch.setattr(q, "update_summary", lambda *a: None)
    submitted = []
    monkeypatch.setattr(q._worker, "submit", lambda fn, i: submitted.append(i))
    yield aid, d, submitted
    shutil.rmtree(d, ignore_errors=True)


def test_report_keeps_events_corrected_while_it_was_written(client, finished, monkeypatch):
    from pitchlab import server
    aid, d, _ = finished
    started, go = threading.Event(), threading.Event()

    def report(result):
        started.set()
        assert go.wait(20)
        return {"text": "x"}
    monkeypatch.setattr(server, "claude_report", report)
    got = []
    th = threading.Thread(target=lambda: got.append(client.post(f"/api/analyses/{aid}/report")))
    th.start()
    assert started.wait(10)
    assert client.post(f"/api/analyses/{aid}/events", json={"fp": 4}).status_code == 200
    go.set()
    th.join()
    result = storage.read_json(d / "result.json")
    assert result["events"] == {"fp": 4}                          # went back to 10
    assert got[0].json() == result["llm_report"] == {"text": "x", "stale": True}
    assert "stale" not in client.post(f"/api/analyses/{aid}/report").json()


def test_rerun_changes_options_and_discards_the_summary(client, finished):
    aid, d, submitted = finished
    url = f"/api/analyses/{aid}"
    assert client.post(f"{url}/rerun", json={"capture_fps": 5}).status_code == 422
    assert client.post(f"{url}/rerun", json={"nonsense": 5}).status_code == 422
    assert not submitted and client.get(url).json()["meta"]["status"] == "done"
    r = client.post(f"{url}/rerun", json={"capture_fps": 240, "trim_start_s": 1.5, "throws": None})
    assert r.status_code == 202 and submitted == [aid]
    meta = client.get(url).json()["meta"]
    assert meta["status"] == "queued" and meta["summary"] is None
    assert (meta["options"]["capture_fps"], meta["options"]["trim_start_s"], meta["options"]["throws"]) == (240, 1.5, "auto")
    assert client.post(f"{url}/rerun").status_code == 409         # already waiting
    storage.write_json(d / "meta.json", storage.read_json(d / "meta.json") | {"status": "failed"})
    assert client.post(f"{url}/rerun", json={"capture_fps": None}).status_code == 202
    assert client.get(url).json()["meta"]["options"]["capture_fps"] is None
    (d / "input.mp4").unlink()
    storage.write_json(d / "meta.json", storage.read_json(d / "meta.json") | {"status": "failed"})
    assert client.post(f"{url}/rerun").status_code == 409


def test_results_of_an_older_version_are_flagged_until_rerun(client, finished):
    from pitchlab import server
    aid, d, submitted = finished
    url = f"/api/analyses/{aid}"

    def listed():
        return next(m for m in client.get("/api/analyses").json() if m["id"] == aid)["outdated"]
    assert client.get(url).json()["outdated"] is False and listed() is False
    storage.write_json(d / "result.json", storage.read_json(d / "result.json") | {"analysis_version": "0.1.0"})
    server.jobs._write_meta(aid, summary={"warnings": 0})         # what 0.1.0 stored
    assert client.get(url).json()["outdated"] is True and listed() is True
    # an edit recomputes with the current code, but from the poses the old version estimated
    assert client.post(f"{url}/events", json={"fp": 4}).json()["outdated"] is True
    current = {"analysis_version": server.jobs.current_version()}
    storage.write_json(d / "result.json", storage.read_json(d / "result.json") | current)
    server.jobs._write_meta(aid, summary=current)
    assert client.get(url).json()["outdated"] is True and listed() is True
    assert client.post(f"{url}/rerun").status_code == 202 and submitted == [aid]
    server.jobs._write_meta(aid, status="done", summary=current)
    assert client.get(url).json()["outdated"] is False and listed() is False


# ------------------------------------------------------------------ frontend logic, in node
STATIC = Path(jobs_mod.__file__).parent / "static"


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_chart_masks_csv_and_height_entry(tmp_path):
    for name in ("charts", "forms"):
        shutil.copy(STATIC / f"{name}.js", tmp_path / f"{name}.mjs")
    (tmp_path / "t.mjs").write_text("""
import { linePaths, peakIndex, seriesCsv } from "./charts.mjs";
import { heightFromFeet, inRange, checkTrim } from "./forms.mjs";
const err = f => { try { return f(); } catch (e) { return e.message; } };
const p = (v, m) => linePaths(v, m, i => i, y => y);
console.log(JSON.stringify({
  old: p([1, 2, 3], undefined), gap: p([1, 2, 3, 4, 5], [true, true, false, true, true]), hole: p([1, null, 3, 4], null),
  peaks: [peakIndex([1, 9, 2, 3]), peakIndex([1, 9, 2, 3], [true, false, true, true]),
          peakIndex([1, 9, 2, 3], [true, true, false, true]), peakIndex([1, 9, 2, 3, 4], [true, true, true, true, false]), peakIndex([null])],
  csv: seriesCsv({ sample: [0, 7], t_ms: [-1, 0], a: [5, null], arm_measured: [true, false] }, "arm_measured"),
  oldCsv: seriesCsv({ sample: [0], t_ms: [0], a: [5] }, "arm_measured"),
  h: [heightFromFeet("5", "11"), heightFromFeet("", "71"), heightFromFeet("6", ""), heightFromFeet("", "")],
  bad: [err(() => heightFromFeet("5.11", "")), err(() => heightFromFeet("5", "13")), err(() => heightFromFeet("3", "0")),
        err(() => inRange("5", 15, 2000, "Capture frame rate", "fps")), err(() => checkTrim("3", "2"))],
}));
""", encoding="utf-8")
    run = subprocess.run(["node", "t.mjs"], cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout)
    assert out["old"] == {"solid": "M0.0,1.0L1.0,2.0L2.0,3.0", "dashed": ""}
    assert out["gap"] == {"solid": "M0.0,1.0L1.0,2.0M3.0,4.0L4.0,5.0", "dashed": "M1.0,2.0L2.0,3.0L3.0,4.0"}
    assert out["hole"]["solid"] == "M0.0,1.0h0M2.0,3.0L3.0,4.0"
    assert out["peaks"] == [1, -1, -1, 1, -1]
    assert out["csv"] == ["frame,t_ms,measured,a", "1,-1,yes,5", "8,0,no,"]       # frames as on the page, from 1
    assert out["oldCsv"] == ["frame,t_ms,a", "1,0,5"]
    assert out["h"] == [pytest.approx(180.34), pytest.approx(180.34), pytest.approx(182.88), None]
    assert "5 ft 11 in, not 5.11" in out["bad"][0] and "0 to 11.9" in out["bad"][1] and "4 ft 0 in" in out["bad"][2]
    assert "15 and 2000 fps" in out["bad"][3] and "after the start" in out["bad"][4]
