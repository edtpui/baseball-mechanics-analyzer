"""Skeleton overlay video and event key frames."""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .skeleton import MP, MP_EDGES
from ..render import dashed_line
from ..storage import replace_file
from ..video_io import H264Writer, iter_frames, scaled_size

# BGR colours: rear (top-hand) arm stands out, lead arm second, lead leg green, the rest neutral.
REAR_ARM = (40, 170, 255)
LEAD_ARM = (230, 160, 60)
BODY = (235, 235, 235)
LEAD_LEG = (120, 220, 120)
BAT = (220, 90, 255)
BAT_PATH = (255, 190, 255)
EVENT_LABELS = {"lift": "Leg lift", "load": "Load (max hip coil)", "fp": "Foot plant", "contact": "Contact"}


def _edge_colour(a: int, b: int, bats: str) -> tuple[int, int, int]:
    rear, lead = ("r", "l") if bats == "R" else ("l", "r")
    rear_arm = {MP[f"{rear}_shoulder"], MP[f"{rear}_elbow"], MP[f"{rear}_wrist"]}
    lead_arm = {MP[f"{lead}_shoulder"], MP[f"{lead}_elbow"], MP[f"{lead}_wrist"]}
    lead_leg = {23, 25, 27, 29, 31} if bats == "R" else {24, 26, 28, 30, 32}
    if a in rear_arm and b in rear_arm:
        return REAR_ARM
    if a in lead_arm and b in lead_arm:
        return LEAD_ARM
    if a in lead_leg and b in lead_leg:
        return LEAD_LEG
    return BODY


def draw_skeleton(frame: np.ndarray, pts: np.ndarray, bats: str, scale: float,
                  measured: np.ndarray | None = None) -> None:
    """Limbs that were reconstructed rather than seen (`measured` False at either end) are dashed, their joints hollow."""
    th = max(2, int(round(3 * scale)))
    for a, b in MP_EDGES:
        pa, pb = pts[a], pts[b]
        if np.isfinite(pa).all() and np.isfinite(pb).all():
            colour = _edge_colour(a, b, bats)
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


def draw_bat(frame: np.ndarray, bat: dict, t: np.ndarray, k: int, s: np.ndarray, scale: float) -> None:
    """The bat at sample k, a mark on its sweet spot, and the path of the barrel's end since the swing started."""
    th = max(2, int(round(3 * scale)))
    tip = bat["tip"] * s
    trail = np.flatnonzero((t >= bat["start_t"]) & (t <= t[k]) & np.isfinite(tip).all(axis=1))
    if trail.size > 1:
        cv2.polylines(frame, [np.round(tip[trail]).astype(np.int32)], False, BAT_PATH, max(1, th - 1), cv2.LINE_AA)
    if np.isfinite(tip[k]).all():
        a, b, c = (tuple(int(round(v)) for v in p) for p in (bat["knob"][k] * s, tip[k], bat["sweet"][k] * s))
        cv2.line(frame, a, b, (30, 30, 30), th + 2, cv2.LINE_AA)
        cv2.line(frame, a, b, BAT, th, cv2.LINE_AA)
        cv2.circle(frame, c, th + 2, (255, 255, 255), -1, cv2.LINE_AA)


def _label(frame: np.ndarray, text: str, scale: float, y: int | None = None) -> None:
    fs = 0.6 * scale
    th = max(1, int(round(1.5 * scale)))
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
    y = y if y is not None else int(10 * scale) + h
    cv2.rectangle(frame, (int(8 * scale), y - h - int(6 * scale)), (int(8 * scale) + w + int(10 * scale), y + base + int(2 * scale)),
                  (20, 20, 20), -1)
    cv2.putText(frame, text, (int(13 * scale), y), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)


def render_overlay(video_path: Path, out_path: Path, frame_index: np.ndarray, image_pts: np.ndarray,
                   analysis_size: tuple[int, int], bats: str, fps: float, max_side: int,
                   start_s: float | None, end_s: float | None,
                   progress: Callable[[float], None] | None = None,
                   measured: np.ndarray | None = None, bat: dict | None = None,
                   t: np.ndarray | None = None) -> tuple[int, int]:
    """Write the analysed frames with the skeleton drawn on them. Returns the output size."""
    lookup = {int(fi): k for k, fi in enumerate(frame_index)}
    out_size: tuple[int, int] | None = None
    writer: H264Writer | None = None
    fresh = out_path.with_name(f"{out_path.stem}.{uuid.uuid4().hex[:8]}{out_path.suffix}")      # the old video stays playable meanwhile
    total = len(frame_index)
    done = 0
    try:
        for i, _, frame in iter_frames(video_path, max_side=max_side, start_s=start_s, end_s=end_s):
            k = lookup.get(i)
            if k is None:
                continue
            if writer is None:
                out_size = scaled_size(frame.shape[1], frame.shape[0], max_side)
                writer = H264Writer(fresh, out_size, fps)
            sx = frame.shape[1] / analysis_size[0]
            sy = frame.shape[0] / analysis_size[1]
            pts = image_pts[k] * np.array([sx, sy])
            scale = frame.shape[0] / 540.0
            draw_skeleton(frame, pts, bats, scale, None if measured is None else measured[k])
            if bat is not None:
                draw_bat(frame, bat, t, k, np.array([sx, sy]), scale)
            _label(frame, f"frame {k + 1}", scale)
            writer.write(frame)
            done += 1
            if progress and done % 10 == 0:
                progress(done / total)
        if writer is None:
            raise RuntimeError("no frames were rendered")
        writer.close()
        writer = None
        replace_file(fresh, out_path)
    finally:
        if writer is not None:
            writer.close()
        fresh.unlink(missing_ok=True)
    return out_size


def render_keyframes(video_path: Path, out_dir: Path, frame_index: np.ndarray, image_pts: np.ndarray,
                     analysis_size: tuple[int, int], bats: str, events: dict[str, int | None],
                     max_side: int, start_s: float | None, end_s: float | None,
                     measured: np.ndarray | None = None, bat: dict | None = None,
                     t: np.ndarray | None = None) -> dict[str, str]:
    """JPEG of each event frame with the skeleton. Returns event -> file name."""
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted: dict[int, list[tuple[str, int]]] = {}
    for name, k in events.items():
        if k is not None:
            wanted.setdefault(int(frame_index[k]), []).append((name, k))
    if not wanted:
        return {}
    last = max(wanted)
    files: dict[str, str] = {}
    for i, _, frame in iter_frames(video_path, max_side=max_side, start_s=start_s, end_s=end_s):
        for name, k in wanted.get(i, []):
            img = frame.copy()
            sx = img.shape[1] / analysis_size[0]
            sy = img.shape[0] / analysis_size[1]
            scale = img.shape[0] / 540.0
            draw_skeleton(img, image_pts[k] * np.array([sx, sy]), bats, scale,
                          None if measured is None else measured[k])
            if bat is not None:
                draw_bat(img, bat, t, k, np.array([sx, sy]), scale)
            _label(img, EVENT_LABELS.get(name, name), scale)
            fname = f"{name}.jpg"
            cv2.imwrite(str(out_dir / fname), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            files[name] = fname
        if i >= last:
            break
    return files
