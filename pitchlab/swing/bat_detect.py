"""Finding the bat in the video.

The bat is the long thin thing that sweeps around the hands. In a static shot nothing else moves like that, so the
search works on what changed: a pixel belongs to something passing through when it differs both from the same pixel a
moment earlier and a moment later. From points around the hands the moving pixels are read along rays in every
direction; the bat is the ray that is filled from the hands to a clear end. The best direction and length through all
frames together (dynamic programming) is the bat's track, so one confusing frame does not derail it.

Positions are pixels of the analysed frames. A blurred bat covers the fan it swept during the exposure; its middle is
the bat's position at the middle of the exposure.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

ANGLE_STEP_DEG = 3.0
N_RADII = 48
MAX_SPIN_DEG_S = 5200.0       # fastest turn of the bat in the picture (foreshortened bats turn faster than real ones)
LAG_S = 0.035                 # how long before and after a frame the same pixel is compared


@dataclass
class BatTrack2D:
    frames: np.ndarray        # (K,) sample indices
    grip: np.ndarray          # (K, 2) where the bat's axis passes the hands
    tip: np.ndarray           # (K, 2) end of the barrel
    score: np.ndarray         # (K,) 0..1 how clearly the bat stands out


def moving(frames: np.ndarray, k: int, lag: int) -> np.ndarray:
    """(H, W) float 0..1: how different frame k is from both `lag` frames earlier and later."""
    a, b = max(k - lag, 0), min(k + lag, len(frames) - 1)
    f = frames[k]
    d1, d2 = cv2.absdiff(f, frames[a]).max(axis=2), cv2.absdiff(f, frames[b]).max(axis=2)
    d = np.minimum(d1, d2) if a < k < b else (d2 if a == k else d1)
    return np.clip(cv2.GaussianBlur(d, (0, 0), 1.2).astype(np.float32) / 40.0, 0.0, 1.0)


def ray_profiles(fg: np.ndarray, anchors: np.ndarray, angles: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """(A, TH, R) foreground read along rays from each anchor."""
    d = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    p = anchors[:, None, None, :] + radii[None, None, :, None] * d[None, :, None, :]
    m = p.reshape(len(anchors) * len(angles), len(radii), 2).astype(np.float32)
    return cv2.remap(fg, m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderValue=0).reshape(len(anchors), len(angles), len(radii))


def _frame_scores(prof: np.ndarray, radii: np.ndarray, bat_px: float) -> tuple[np.ndarray, np.ndarray]:
    """Best score over anchors for every (direction, end radius): how full the barrel part of the ray is, minus how
    full the ray is beyond its end. Returns (TH, R) scores and the anchor that gave them."""
    dr = radii[1] - radii[0]
    cum = np.concatenate([np.zeros(prof.shape[:2] + (1,), np.float32), np.cumsum(prof, axis=2)], axis=2)
    R = len(radii)
    barrel = max(2, int(round(0.42 * bat_px / dr)))      # the wide part; a dark handle may not stand out
    beyond = max(2, int(round(0.22 * bat_px / dr)))
    i = np.arange(R)
    lo = np.maximum(i - barrel, 0)
    hi = np.minimum(i + 1 + beyond, R)
    inside = (cum[:, :, i + 1] - cum[:, :, lo]) / np.maximum(i + 1 - lo, 1)
    outside = np.where(hi > i + 1, (cum[:, :, hi] - cum[:, :, i + 1]) / np.maximum(hi - i - 1, 1), 0.0)
    s = inside - outside
    s[:, :, radii < 0.25 * bat_px] = -1.0
    a = s.argmax(axis=0)
    return np.take_along_axis(s, a[None], 0)[0], a


def track(frames: np.ndarray, t: np.ndarray, hands: np.ndarray, bat_px: float, spin: float = 0.0,
          fg: np.ndarray | None = None) -> BatTrack2D:
    """`frames` (K, H, W, 3) around the swing at times `t`; `hands` (K, 2) rough place of the hands; `bat_px` the length
    of the bat seen broadside. `spin` is the sign of the expected turn in the picture (y down), 0 when unknown."""
    K = len(frames)
    dt = float(np.median(np.diff(t)))
    lag = max(1, int(round(LAG_S / dt)))
    angles = np.radians(np.arange(0.0, 360.0, ANGLE_STEP_DEG))
    radii = np.linspace(0.05, 1.35, N_RADII) * bat_px
    off = np.array([(x, y) for x in (-0.24, -0.12, 0.0, 0.12, 0.24) for y in (-0.2, -0.1, 0.0, 0.1, 0.2)]) * bat_px
    S = np.empty((K, len(angles), N_RADII), np.float32)
    anchor = np.empty((K, len(angles), N_RADII), np.int16)
    for k in range(K):
        m = moving(frames, k, lag) if fg is None else fg[k]
        S[k], anchor[k] = _frame_scores(ray_profiles(m, hands[k] + off, angles, radii), radii, bat_px)

    # best path over (direction, end radius)
    reach = max(1, int(np.ceil(MAX_SPIN_DEG_S * dt / ANGLE_STEP_DEG)))
    step_r = max(1, int(np.ceil(0.06 * dt * 240 * bat_px / (radii[1] - radii[0]))))
    cost = S[0].copy()
    back = np.zeros((K, len(angles), N_RADII, 2), np.int16)
    for k in range(1, K):
        best = np.full_like(cost, -np.inf)
        for da in range(-reach, reach + 1):
            turn = da * ANGLE_STEP_DEG / dt
            pen = 0.10 * abs(turn) / MAX_SPIN_DEG_S + (0.25 if spin and turn * spin < 0 and abs(da) > 1 else 0.0)
            prev = np.roll(cost, da, axis=0)
            for d in range(-step_r, step_r + 1):
                c = np.full_like(prev, -np.inf)
                c[:, max(d, 0):N_RADII + min(d, 0)] = prev[:, max(-d, 0):N_RADII - max(d, 0)]
                c = c - pen - 0.02 * abs(d) / step_r
                up = c > best
                best[up] = c[up]
                back[k, ..., 0][up] = da
                back[k, ..., 1][up] = d
        cost = best + S[k]
    a, r = np.unravel_index(int(np.argmax(cost)), cost.shape)
    path = np.empty((K, 2), int)
    for k in range(K - 1, -1, -1):
        path[k] = a, r
        da, d = back[k, a, r]
        a, r = (a - da) % len(angles), r - d
    th, rr = angles[path[:, 0]], radii[path[:, 1]]
    grip = hands + off[anchor[np.arange(K), path[:, 0], path[:, 1]]]
    tip = grip + rr[:, None] * np.stack([np.cos(th), np.sin(th)], axis=1)
    return BatTrack2D(np.arange(K), grip, tip, S[np.arange(K), path[:, 0], path[:, 1]])


def refine(fg: np.ndarray, grip: np.ndarray, tip: np.ndarray, bat_px: float, rounds: int = 3) -> tuple[np.ndarray, np.ndarray, float]:
    """Sharpen one rough detection: the axis is the line through the middles of the moving band across the bat, the end
    is where the band stops. Returns (grip, tip, SD of the end in pixels); the grip slides along the new axis."""
    n_u, half = 64, 0.30
    sd = 0.05 * bat_px
    for it in range(rounds):
        d = tip - grip
        L = float(np.hypot(*d))
        if L < 0.15 * bat_px:
            return grip, tip, 0.15 * bat_px
        d = d / L
        n = np.array([-d[1], d[0]])
        u = np.linspace(-0.62, 0.30, n_u) * bat_px              # along the axis, 0 = the present end
        w = half if it == 0 else 0.22
        v = np.linspace(-w, w, 45) * bat_px
        p = tip + u[:, None, None] * d + v[None, :, None] * n
        m = p.astype(np.float32)
        patch = cv2.remap(fg, m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderValue=0)      # (U, V)
        # the connected band around the axis at each station
        keep = np.zeros_like(patch, bool)
        c = len(v) // 2
        for i in range(n_u):
            on = patch[i] > 0.35
            near = np.flatnonzero(on[c - 8:c + 9]) + c - 8
            if near.size == 0:
                continue
            j0 = j1 = int(near[np.argmin(np.abs(near - c))])
            while j0 > 0 and on[j0 - 1]:
                j0 -= 1
            while j1 < len(v) - 1 and on[j1 + 1]:
                j1 += 1
            keep[i, j0:j1 + 1] = True
        mass = (patch * keep).sum(axis=1) * (v[1] - v[0])
        body = (u < -0.04 * bat_px) & (u > -0.42 * bat_px) & (mass > 0)
        if body.sum() < 6:
            break
        mid = (patch * keep * v).sum(axis=1)[body] * (v[1] - v[0]) / mass[body]
        width = keep[body].sum(axis=1)
        good = width <= 2.2 * np.median(width) + 2                 # stations merged with the body are wider
        if good.sum() < 5:
            break
        W = np.ones(good.sum())
        for _ in range(4):
            slope, icpt = np.polyfit(u[body][good], mid[good], 1, w=W)
            r = mid[good] - (slope * u[body][good] + icpt)
            s = max(1.4826 * np.median(np.abs(r)), 0.5)
            W = 1.0 / np.sqrt(1.0 + (r / (2 * s)) ** 2)
        slope = float(np.clip(slope, -0.5, 0.5))
        axis = d + slope * n
        axis /= np.hypot(*axis)
        origin = tip + icpt * n
        # the end: half level of the band's filling, read near the axis
        s_u = np.linspace(-0.45, 0.30, 151) * bat_px
        q = np.median(width[good]) * (v[1] - v[0]) * 0.22
        lat = np.linspace(-q, q, 7)
        pp = (origin + s_u[:, None, None] * axis + lat[None, :, None] * np.array([-axis[1], axis[0]])).astype(np.float32)
        line = np.median(cv2.remap(fg, pp[..., 0], pp[..., 1], cv2.INTER_LINEAR, borderValue=0), axis=1)
        level = np.percentile(line[s_u < -0.05 * bat_px], 75)
        under = line < 0.5 * level
        runs = np.flatnonzero(under & (s_u > -0.30 * bat_px))
        need = max(3, int(0.06 * bat_px / (s_u[1] - s_u[0])))      # empty for a while, not a dark mark on the bat
        end = next((i for i in runs if under[i:i + need].all()), None)
        if end is None or level < 0.2:
            tip = origin
            sd = 0.10 * bat_px
        else:
            tip = origin + s_u[end] * axis
            edge = np.flatnonzero(line[max(end - 40, 0):end + 20] > 0.2 * level)
            sd = max(1.5, 0.015 * bat_px) if edge.size else 0.05 * bat_px
        grip = tip - axis * L
    return grip, tip, float(sd)
