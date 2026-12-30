"""Skeleton overlay video and event key frames."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .skeleton import MP, MP_EDGES
from .video_io import H264Writer, iter_frames, scaled_size

# BGR colours: throwing arm stands out, glove side muted, legs neutral.
THROW = (40, 170, 255)
GLOVE = (200, 160, 90)
BODY = (235, 235, 235)
LEAD = (120, 220, 120)
EVENT_LABELS = {"pkh": "Peak knee height", "fp": "Foot plant", "mer": "Max layback", "br": "Release"}


def _edge_colour(a: int, b: int, throws: str) -> tuple[int, int, int]:
    t_side = {MP["r_shoulder"], MP["r_elbow"], MP["r_wrist"]} if throws == "R" else \
        {MP["l_shoulder"], MP["l_elbow"], MP["l_wrist"]}
    g_side = {MP["l_shoulder"], MP["l_elbow"], MP["l_wrist"]} if throws == "R" else \
        {MP["r_shoulder"], MP["r_elbow"], MP["r_wrist"]}
    lead_leg = {23, 25, 27, 29, 31} if throws == "R" else {24, 26, 28, 30, 32}
    if a in t_side and b in t_side:
        return THROW
    if a in g_side and b in g_side:
        return GLOVE
    if a in lead_leg and b in lead_leg:
        return LEAD
    return BODY


def dashed_line(frame: np.ndarray, a: np.ndarray, b: np.ndarray, colour, thickness: int, scale: float) -> None:
    length = float(np.linalg.norm(np.asarray(b) - np.asarray(a)))
    n = max(1, int(length / (9.0 * max(scale, 0.3))))
    for k in range(0, n, 2):
        p, q = (a + (b - a) * (k + d) / n for d in (0.0, 1.0))
        cv2.line(frame, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), colour, thickness, cv2.LINE_AA)


def draw_skeleton(frame: np.ndarray, pts: np.ndarray, throws: str, scale: float,
                  measured: np.ndarray | None = None) -> None:
    """Limbs that were reconstructed rather than seen (`measured` False at either end) are dashed, their joints hollow."""
    th = max(2, int(round(3 * scale)))
    for a, b in MP_EDGES:
        pa, pb = pts[a], pts[b]
        if np.isfinite(pa).all() and np.isfinite(pb).all():
            colour = _edge_colour(a, b, throws)
            if measured is None or (measured[a] and measured[b]):
                cv2.line(frame, tuple(int(v) for v in pa), tuple(int(v) for v in pb), colour, th, cv2.LINE_AA)
            else:
                dashed_line(frame, pa, pb, colour, th, scale)
    for i in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
        p = pts[i]
        if np.isfinite(p).all():
            cv2.circle(frame, (int(p[0]), int(p[1])), th + 1, (30, 30, 30), -1, cv2.LINE_AA)
            fill = (255, 255, 255) if measured is None or measured[i] else (30, 30, 30)
            cv2.circle(frame, (int(p[0]), int(p[1])), th, fill, -1, cv2.LINE_AA)
            if fill != (255, 255, 255):
                cv2.circle(frame, (int(p[0]), int(p[1])), th + 1, (255, 255, 255), 1, cv2.LINE_AA)


def _label(frame: np.ndarray, text: str, scale: float, y: int | None = None) -> None:
    fs = 0.6 * scale
    th = max(1, int(round(1.5 * scale)))
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
    y = y if y is not None else int(10 * scale) + h
    cv2.rectangle(frame, (int(8 * scale), y - h - int(6 * scale)), (int(8 * scale) + w + int(10 * scale), y + base + int(2 * scale)),
                  (20, 20, 20), -1)
    cv2.putText(frame, text, (int(13 * scale), y), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)


def render_overlay(video_path: Path, out_path: Path, frame_index: np.ndarray, image_pts: np.ndarray,
                   analysis_size: tuple[int, int], throws: str, fps: float, max_side: int,
                   start_s: float | None, end_s: float | None,
                   progress: Callable[[float], None] | None = None,
                   measured: np.ndarray | None = None) -> tuple[int, int]:
    """Write the analysed frames with the skeleton drawn on them. Returns the output size."""
    lookup = {int(fi): k for k, fi in enumerate(frame_index)}
    out_size: tuple[int, int] | None = None
    writer: H264Writer | None = None
    total = len(frame_index)
    done = 0
    try:
        for i, _, frame in iter_frames(video_path, max_side=max_side, start_s=start_s, end_s=end_s):
            k = lookup.get(i)
            if k is None:
                continue
            if writer is None:
                out_size = scaled_size(frame.shape[1], frame.shape[0], max_side)
                writer = H264Writer(out_path, out_size, fps)
            sx = frame.shape[1] / analysis_size[0]
            sy = frame.shape[0] / analysis_size[1]
            pts = image_pts[k] * np.array([sx, sy])
            scale = frame.shape[0] / 540.0
            draw_skeleton(frame, pts, throws, scale, None if measured is None else measured[k])
            _label(frame, f"frame {k + 1}", scale)
            writer.write(frame)
            done += 1
            if progress and done % 10 == 0:
                progress(done / total)
    finally:
        if writer is not None:
            writer.close()
    if out_size is None:
        raise RuntimeError("no frames were rendered")
    return out_size


def render_keyframes(video_path: Path, out_dir: Path, frame_index: np.ndarray, image_pts: np.ndarray,
                     analysis_size: tuple[int, int], throws: str, events: dict[str, int | None],
                     max_side: int, start_s: float | None, end_s: float | None,
                     measured: np.ndarray | None = None) -> dict[str, str]:
    """JPEG of each event frame with the skeleton. Returns event -> file name."""
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted: dict[int, list[tuple[str, int]]] = {}       # two events can fall on one frame
    for name, k in events.items():
        if k is not None:
            wanted.setdefault(int(frame_index[k]), []).append((name, k))
    if not wanted:
        return {}
    last = max(wanted)
    files: dict[str, str] = {}
    for i, _, frame in iter_frames(video_path, max_side=max_side, start_s=start_s, end_s=end_s):
        for name, k in wanted.get(i, ()):
            img = frame.copy()
            sx = frame.shape[1] / analysis_size[0]
            sy = frame.shape[0] / analysis_size[1]
            scale = frame.shape[0] / 540.0
            draw_skeleton(img, image_pts[k] * np.array([sx, sy]), throws, scale,
                          None if measured is None else measured[k])
            _label(img, EVENT_LABELS.get(name, name), scale)
            fname = f"{name}.jpg"
            cv2.imwrite(str(out_dir / fname), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            files[name] = fname
        if i >= last:
            break
    return files
