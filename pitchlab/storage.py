"""JSON files of an analysis: writes that survive crashes and concurrent requests, and one lock per analysis.

Editing events, finishing a Claude report and starting a re-run all read result.json or meta.json, change it
and write it back, from different request threads. Whoever does that holds `lock(folder)`, or the slower of two
requests silently puts the old numbers back.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path

import numpy as np

_REPLACE_TRIES = 40          # x 50 ms: Windows refuses to replace or open a file another thread has just opened
_locks: dict[str, threading.RLock] = {}
_locks_guard = threading.Lock()


def lock(folder: Path) -> threading.RLock:
    """The lock of the analysis stored in `folder`; re-entrant, so a helper may take it again."""
    key = os.path.normcase(os.path.abspath(folder))
    with _locks_guard:
        return _locks.setdefault(key, threading.RLock())


def _default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def _finite(o):
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, np.ndarray):
        o = o.tolist()
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None      # strict JSON has no NaN
    return o


def replace_file(src: Path, dst: Path) -> None:
    """Put a finished file in place of `dst` in one step, waiting out a reader on Windows."""
    for attempt in range(_REPLACE_TRIES):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == _REPLACE_TRIES - 1:
                raise
            time.sleep(0.05)


def write_json(path: Path, data: dict) -> None:
    """Replace `path` in one step: a reader, a crash or a power cut sees the old file or the new one, never half
    of it. The temporary name is unique because two requests may write the same file at once."""
    payload = json.dumps(_finite(data), indent=1, allow_nan=False, default=_default).encode("utf-8")
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        replace_file(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path: Path) -> dict:
    for attempt in range(_REPLACE_TRIES):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except PermissionError:                          # being replaced right now (Windows)
            if attempt == _REPLACE_TRIES - 1:
                raise
            time.sleep(0.05)
    raise AssertionError("unreachable")
