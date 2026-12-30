"""Analysis storage and a single-worker background queue.

Each analysis lives in data/analyses/<id>/ with meta.json (status, options), the uploaded file,
pose.npz, result.json, overlay.mp4 and keyframes/. One worker runs at a time: pose estimation already
uses every CPU core, so parallel jobs would only slow each other down.
"""
from __future__ import annotations

import logging
import re
import shutil
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .pipeline import AnalysisError, Options, options_dict, run
from .storage import lock, read_json, write_json

log = logging.getLogger(__name__)
ID_RE = re.compile(r"^[0-9a-f]{12}$")
INTERRUPTED = "The server stopped before this analysis finished. Run it again; the clip is still stored."
UPLOAD_INTERRUPTED = "The server stopped before the upload finished. Upload the clip again."
MAX_RESTARTS = 1             # automatic second tries after a restart; more could loop on a clip that kills the server


class Interrupted(Exception):
    """The server is shutting down; the running analysis stops at the next progress update."""


def summary_of(result: dict) -> dict:
    """The few numbers the analyses list shows, recomputed whenever result.json changes."""
    return {"throws": result["athlete"]["throws"],
            "fps": round(result["video"]["fps_effective"]),
            "camera_view": result["quality"]["camera_view"],
            "warnings": len(result["quality"]["warnings"]),
            "analysis_version": result.get("analysis_version"),
            "predictions": {p["target"]: round(p["value"], 1) for p in result.get("predictions", []) if p["reportable"]}}


def _numbers(result: dict) -> dict:
    """What a report is written from, without the fields that change although the numbers do not."""
    return {k: v for k, v in result.items() if k not in ("llm_report", "computed_utc", "processing_s")}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class NotFound(KeyError):
    pass


class Worker:
    """The one background thread every job queue shares: pose estimation and ball tracking each use every
    CPU core, so two jobs at once would only slow each other down."""

    def __init__(self):
        self._lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None

    def submit(self, fn, *args) -> None:
        with self._lock:
            if self._executor is None:          # created lazily, and again after a shutdown
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="analysis")
            executor = self._executor
        executor.submit(fn, *args)

    def shutdown(self) -> None:
        with self._lock:
            executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)


class Jobs:
    def __init__(self, root: Path, worker: Worker | None = None):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._worker = worker or Worker()
        self._lock = threading.Lock()
        self._live: dict[str, dict] = {}
        self._stopping = threading.Event()

    # ---- storage
    def path(self, analysis_id: str) -> Path:
        if not ID_RE.match(analysis_id or ""):
            raise NotFound(analysis_id)
        p = self.root / analysis_id
        if not (p / "meta.json").exists():
            raise NotFound(analysis_id)
        return p

    def meta(self, analysis_id: str) -> dict:
        p = self.path(analysis_id) / "meta.json"
        with self._lock:
            m = read_json(p)
            live = self._live.get(analysis_id)
        if live and m.get("status") in ("queued", "running"):
            m.update(live)
        return m

    def _write_meta(self, analysis_id: str, **changes) -> dict:
        p = self.root / analysis_id / "meta.json"
        with self._lock:
            m = read_json(p) if p.exists() else {}
            m.update(changes)
            write_json(p, m)
        return m

    def list(self) -> list[dict]:
        out = []
        for d in self.root.iterdir():
            if d.is_dir() and ID_RE.match(d.name) and (d / "meta.json").exists():
                try:
                    out.append(self.meta(d.name))
                except (OSError, ValueError) as exc:
                    log.warning("skipping unreadable analysis %s: %s", d.name, exc)
        return sorted(out, key=lambda m: m.get("created_utc", ""), reverse=True)

    def create(self, filename: str, suffix: str, opts: Options) -> tuple[str, Path]:
        analysis_id = uuid.uuid4().hex[:12]
        d = self.root / analysis_id
        d.mkdir(parents=True)
        self._write_meta(analysis_id, id=analysis_id, created_utc=now(), filename=filename[:200],
                         input_file=f"input{suffix}", options=options_dict(opts), status="uploading",
                         progress=0.0, stage="Uploading")
        return analysis_id, d

    def delete(self, analysis_id: str) -> None:
        with self.lock(analysis_id):
            m = self.meta(analysis_id)
            if m.get("status") in ("queued", "running"):
                raise RuntimeError("analysis is still running")
            shutil.rmtree(self.path(analysis_id))

    def lock(self, analysis_id: str):
        """Held by whoever reads, changes and writes back the files of one analysis (see storage.py)."""
        return lock(self.root / analysis_id)

    def current_version(self) -> str:
        """What a new analysis would be stamped with."""
        return __version__

    def outdated(self, meta: dict, result: dict | None = None) -> bool:
        """Finished with an older version of the analysis, so it lacks fixes made since. Correcting an event
        recomputes the numbers with the current code but not the poses: such a result stays outdated (`old_pose`)."""
        made_with = (result or meta.get("summary") or {}).get("analysis_version")
        return meta.get("status") == "done" and (bool(meta.get("old_pose")) or made_with != self.current_version())

    def recover(self) -> None:
        """Queue analyses again that were waiting or running when the server stopped: the clip is stored, so
        nobody has to upload it twice. A clip that was running gets one second try, in case it is what brought
        the server down. A folder that cannot be read is skipped, never a reason not to start."""
        waiting = []
        for d in self.root.iterdir():
            try:
                if not (d.is_dir() and ID_RE.match(d.name) and (d / "meta.json").exists()):
                    continue
                with self._lock:
                    if d.name in self._live:        # still at work in this process
                        continue
                m = read_json(d / "meta.json")
                status = m.get("status")
                was_running = status == "running" or (status == "failed" and bool(m.get("interrupted")))
                if status == "uploading":
                    self._write_meta(d.name, status="failed", stage="Interrupted", error=UPLOAD_INTERRUPTED)
                elif status == "queued" or was_running:
                    restarts = int(m.get("restarts") or 0) + was_running
                    if restarts > MAX_RESTARTS or not self._upload_complete(d, m):
                        self._write_meta(d.name, status="failed", stage="Interrupted", error=INTERRUPTED, interrupted=False)
                    else:
                        waiting.append((str(m.get("created_utc", "")), d.name, restarts))
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                log.warning("skipping unreadable analysis %s: %s", d.name, exc)
        for _, analysis_id, restarts in sorted(waiting):
            log.info("queueing analysis %s again after a restart", analysis_id)
            self._write_meta(analysis_id, status="queued", stage="Waiting in queue", progress=0.0, error=None,
                             restarts=restarts, interrupted=False)
            self._worker.submit(self._run, analysis_id)

    @staticmethod
    def _upload_complete(d: Path, meta: dict) -> bool:
        p = d / meta["input_file"]
        return p.is_file() and meta.get("size_bytes") in (None, p.stat().st_size)

    # ---- queue
    def submit(self, analysis_id: str) -> None:
        self._write_meta(analysis_id, status="queued", stage="Waiting in queue", progress=0.0, error=None,
                         restarts=0, interrupted=False, old_pose=False)
        self._worker.submit(self._run, analysis_id)

    def rerun(self, analysis_id: str, opts: Options) -> None:
        """Analyse the stored clip again from scratch with `opts`. The old numbers go from the list at once;
        result.json, with any event corrections and Claude report in it, is replaced when the run finishes."""
        with self.lock(analysis_id):
            m = self.meta(analysis_id)
            if m.get("status") in ("queued", "running", "uploading"):
                raise RuntimeError("analysis is still running")
            if not self._upload_complete(self.path(analysis_id), m):
                raise RuntimeError("the uploaded clip is no longer stored; upload it again")
            self._write_meta(analysis_id, options=options_dict(opts), summary=None)
            self.submit(analysis_id)

    def add_report(self, analysis_id: str, written_from: dict, report: dict) -> dict:
        """Store a Claude report that took up to a minute to write in the result as it is now: the events may
        have been corrected meanwhile, and then the new numbers stay and the report is marked stale."""
        with self.lock(analysis_id):
            if self.meta(analysis_id).get("status") != "done":
                raise RuntimeError("the clip was analysed again while the report was being written; write it again")
            rp = self.path(analysis_id) / "result.json"
            result = read_json(rp)
            if _numbers(result) != _numbers(written_from):
                report = report | {"stale": True}
            result["llm_report"] = report
            write_json(rp, result)
        return report

    def update_summary(self, analysis_id: str, result: dict) -> None:
        self._write_meta(analysis_id, summary=summary_of(result))

    def _progress(self, analysis_id: str, frac: float, stage: str) -> None:
        if self._stopping.is_set():
            raise Interrupted()
        with self._lock:
            self._live[analysis_id] = {"progress": round(float(frac), 4), "stage": stage}

    def _run(self, analysis_id: str) -> None:
        d = self.root / analysis_id
        m = read_json(d / "meta.json")
        self._write_meta(analysis_id, status="running", started_utc=now(), stage="Starting")
        t0 = time.time()
        try:
            opts = Options.from_dict(m["options"])
            result = run(d, opts, d / m["input_file"], lambda f, s: self._progress(analysis_id, f, s))
            self._write_meta(analysis_id, status="done", progress=1.0, stage="Done", finished_utc=now(),
                             seconds=round(time.time() - t0, 1), summary=summary_of(result))
        except Exception as exc:  # noqa: BLE001
            self._fail(analysis_id, exc)
        finally:
            with self._lock:
                self._live.pop(analysis_id, None)

    def _fail(self, analysis_id: str, exc: Exception) -> None:
        if isinstance(exc, Interrupted) or self._stopping.is_set():
            # shutting down: MediaPipe's own worker pool refuses work during interpreter shutdown, so
            # whatever failed here failed because of the restart, not the clip
            log.info("analysis %s interrupted by shutdown (%s)", analysis_id, type(exc).__name__)
            self._write_meta(analysis_id, status="failed", stage="Interrupted", error=INTERRUPTED, finished_utc=now(),
                             interrupted=True)
            return
        if isinstance(exc, AnalysisError):
            log.info("analysis %s failed: %s", analysis_id, exc)
            self._write_meta(analysis_id, status="failed", stage="Failed", error=str(exc), finished_utc=now(),
                             interrupted=False)
            return
        log.error("analysis %s crashed:\n%s", analysis_id, "".join(traceback.format_exception(exc)))
        self._write_meta(analysis_id, status="failed", stage="Failed", finished_utc=now(), interrupted=False,
                         error=f"Internal error ({type(exc).__name__}: {exc}). See the server log.")

    def start(self) -> None:
        """Server start: accept work again (a previous shutdown in this process set the stop flag)."""
        self._stopping.clear()
        self.recover()

    def shutdown(self) -> None:
        self._stopping.set()
        self._worker.shutdown()
