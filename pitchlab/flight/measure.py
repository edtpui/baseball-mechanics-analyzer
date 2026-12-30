"""Measuring the ball where the fitted trajectory says it is.

Every frame of the flight is revisited at the predicted position and the ball measured by its outer edge
(blob.measure_crop). Frames the detector missed (the ball in front of the pitcher, low contrast) are
recovered, and the track is extended backward toward the release until the ball is no longer where it
should be. Colour patches of the ball are kept for the spin estimate. Only small crops around the
predictions are held in memory.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .blob import SMALL_D_PX, Crop, Measurement, crop_at, measure_crop, on_body, refine_small
from .detect import frame_times
from .geometry import Camera
from .trajectory import Track, Trajectory, model_diameter

SPIN_PATCH_MIN_D = 12.0      # px: smaller balls are not kept for the seam fit
BACK_S = 0.4                 # how far before the first detection the ball is looked for
GAP_S = 0.12                 # it may be out of sight this long in front of the pitcher's body...
BODY_MIN_D = 5.0             # px: smaller balls are not looked for in front of the pitcher
BODY_SIZE_OFF = 0.30         # log: how far such a ball's size may be from the expected one
SIZE_OFF = 0.13              # an outline this much larger or smaller than its neighbours' is only part of the ball
MAX_EXPOSURE_S = 0.004
SMEAR_IN_D = 0.32            # share of the motion smear that ends up in the fitted circle's diameter, and how far
SMEAR_IN_D_SIGMA = 0.25      # that share varies
GAP_HITS = 2                 # ...if it is then found again in this many frames running


@dataclass
class Measured:
    track: Track
    rows: list[Measurement]
    patches: dict[int, dict] = field(default_factory=dict)   # frame -> {"img", "bg", "center", "radius", "t", ...}


def _spin_patch(c: Crop, m: Measurement) -> dict:
    half = int(np.ceil(1.25 * m.d))
    M = np.array([[1.0, 0.0, half + 0.5 - (m.u - c.x0)], [0.0, 1.0, half + 0.5 - (m.v - c.y0)]])
    size = (2 * half + 1, 2 * half + 1)
    img = cv2.warpAffine(c.img, M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    bg = cv2.warpAffine(c.bg, M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return {"img": img, "bg": bg, "center": (half + 0.5, half + 0.5), "radius": m.d / 2, "t": m.t,
            "uv": (m.u, m.v), "elongation": m.elongation}


def remeasure(path, background: np.ndarray, traj: Trajectory, camera: Camera, track: Track,
              capture_fps: float | None, start_s: float | None, end_s: float | None,
              y_release_max: float = np.inf, y_end: float = -np.inf, y_body_max: float = np.inf) -> Measured:
    """Re-measure every frame of the flight where `traj` puts the ball. The track is extended backward toward the
    release (y_release_max, m: no farther from the plate than this) and forward to y_end. Forward, it stops at
    the second consecutive frame without the ball; backward it may bridge a longer gap, because the ball is
    often lost for a few frames in front of the pitcher's body. In front of the body itself it is looked for only
    once it is y_body_max from the plate: nearer the release that would find it in the hand."""
    first, last = int(track.frame.min()), int(track.frame.max())
    t_first = float(track.t.min())
    dt = float(np.median(np.diff(track.t))) if len(track) > 1 else 1 / 240.0
    crops: dict[int, Crop] = {}
    for i, t, frame in frame_times(path, start_s, end_s, capture_fps):
        if t < t_first - BACK_S:
            continue
        P = traj.pos(t)
        if i > last and P[1] < y_end:
            break
        uv, z = camera.project(P)
        if z[0] <= 0.3 or (i < first and P[1] > y_release_max):
            continue
        d_pred = max(float(model_diameter(P[None, :], camera)[0]), 2.0)
        c = crop_at(frame, background, uv[0], d_pred, t, camera=camera)
        if c is not None:
            c.motion = (camera.project(traj.pos(t + 1e-3))[0][0] - uv[0]) / 1e-3
            crops[i] = c

    rows: dict[int, Measurement] = {}

    def measure(i: int) -> Measurement | None:
        """The ball in frame i, looked for where its nearest measured neighbours suggest: a rough trajectory is
        off by a few pixels far from what it was fitted to, but by about the same as next door."""
        c = crops[i]
        near = [rows[k] for k in sorted(rows, key=lambda k: abs(k - i))[:3]]
        if near:
            c.uv_pred = centre[i] + np.median([[m.u, m.v] - centre[m.frame] for m in near], axis=0)
        m = measure_crop(c)
        if m is None and c.d_pred >= BODY_MIN_D and traj.pos(c.t)[1] <= y_body_max:
            flat = on_body(c)
            m = None if flat is None else measure_crop(flat)
            if m is not None and abs(np.log(m.d / c.d_pred)) < BODY_SIZE_OFF:
                crops[i] = flat
            else:
                m = None
        if m is not None:
            m.frame = i
        return m

    centre = {i: c.uv_pred.copy() for i, c in crops.items()}
    inside = [k for k in sorted(crops) if first <= k <= last]
    known = set(track.frame.tolist())
    for i in [k for k in inside if k in known] + [k for k in inside if k not in known]:
        if (m := measure(i)) is not None:
            rows[i] = m

    def extend(order: list[int], max_gap: int) -> None:
        misses, waiting = 0, []
        for i in order:
            m = measure(i)
            if m is None:
                misses += 1 + len(waiting)           # a lone hit after a gap is chance
                waiting = []
                if misses > max_gap:
                    return
            elif misses <= 1:
                rows[i], misses = m, 0
            else:
                waiting.append(m)
                if len(waiting) >= GAP_HITS:
                    rows.update({w.frame: w for w in waiting})
                    misses, waiting = 0, []

    extend(sorted((k for k in crops if k < first), reverse=True), max(1, int(round(GAP_S / dt))))
    extend(sorted(k for k in crops if k > last), 1)
    ms = [rows[k] for k in sorted(rows)]
    ms = ms[:len(ms) - _resting([[m.u, m.v] for m in ms], [centre[m.frame] for m in ms])]
    d, extra = _diameters(ms, crops)
    for k, m in enumerate(ms):
        # part of the outline missing: the size is wrong and the centre is off by half as much
        if crops[m.frame].d_pred < SMALL_D_PX or not np.isfinite(d[k]):
            ms[k] = refine_small(crops[m.frame], m)
    patches = {m.frame: _spin_patch(crops[m.frame], m) for m in ms if m.d >= SPIN_PATCH_MIN_D}
    tr = Track(frame=np.array([m.frame for m in ms], int), t=np.array([m.t for m in ms]),
               uv=np.array([[m.u, m.v] for m in ms]).reshape(-1, 2), d=d, sig_uv=np.array([m.sig_uv for m in ms]),
               d_kind=np.array([m.kind for m in ms], int), d_extra=extra)
    return Measured(track=tr, rows=ms, patches=patches)


REST_PX = 0.8                # a ball that stays this still...
REST_MIN_MOVE_PX = 2.5       # ...while the flight goes on for this far has stopped (in the glove, or its ghost there)


def _resting(uv, predicted) -> int:
    """How many of the last measurements show something that has stopped."""
    uv, predicted = np.asarray(uv, float).reshape(-1, 2), np.asarray(predicted, float).reshape(-1, 2)
    n = 0
    for k in range(3, len(uv) + 1):
        if np.ptp(uv[-k:], axis=0).max() > REST_PX:
            break
        if np.linalg.norm(predicted[-1] - predicted[-k]) >= REST_MIN_MOVE_PX:
            n = k
    return n


def _diameters(ms: list[Measurement], crops: dict[int, Crop]) -> tuple[np.ndarray, np.ndarray]:
    """Diameters without the motion smear of the exposure, NaN where the outline is not the whole ball's, and
    what the smear adds to their uncertainty. The exposure time, one for the clip, comes from how much longer
    than wide the fast, large images are."""
    d = np.array([m.d for m in ms])
    if not len(ms):
        return d, d
    speed = np.array([np.linalg.norm(crops[m.frame].motion) for m in ms])
    smear = np.array([m.smear for m in ms])
    ok = np.isfinite(smear) & (d >= SPIN_PATCH_MIN_D) & (speed > 0)
    exposure = 0.0
    if ok.sum() >= 5:
        fast = ok & (speed >= np.median(speed[ok]))
        exposure = float(np.clip(np.median(smear[fast] / speed[fast]), 0.0, MAX_EXPOSURE_S))
    px = np.minimum(exposure * speed, d)
    d = d - SMEAR_IN_D * px
    ratio = np.log(d / np.array([crops[m.frame].d_pred for m in ms]))
    typical = np.array([np.median(ratio[max(0, k - 12):k + 13]) for k in range(len(ms))])
    d[np.abs(ratio - typical) > SIZE_OFF] = np.nan
    return d, SMEAR_IN_D_SIGMA * px
