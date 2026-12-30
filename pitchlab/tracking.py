"""Recovering body parts the pose model lost or misplaced, for pitches and swings alike.

1. `extra_passes`: when the delivery is badly tracked (body parts missing, collapsing or doubled up), the pose
   model is run again over that stretch only, on a brightened crop around the athlete, forwards and backwards in
   time. The passes fail on different frames, so together they cover far more of the motion than any one.
2. `reconstruct`: a motion prior learned from motion-capture data (motion_prior.py) decides per frame which
   pass and which left/right labelling is a body making this motion, discards positions no body could be in, and
   fills what is still missing with the way real athletes move through it.
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import motion_prior
from .motion_prior import MotionPrior, camera_depth, camera_matrix, carry_residual
from .pose import PoseTrack, estimate
from .signals import fill_gaps
from .video_io import iter_frames

log = logging.getLogger(__name__)

# Noise of a well-tracked landmark in leg lengths, joints in the order of motion_prior (arm, arm, leg, leg)
JOINT_SD = np.array([.05, .06, .07, .05, .06, .07, .04, .05, .05, .04, .05, .05])
MIRROR_SD = 1.5             # left/right exchanged candidates are a little less credible
ARM_VISIBILITY = 0.5        # elbows and wrists below this confidence are guesses
BODY_VISIBILITY = 0.3
MIN_BODY_JOINTS = 6         # of 12 believable, or the pelvis of that frame is not trusted either
RETRY_BAD_FRACTION = 0.12   # share of badly tracked frames in the delivery that triggers the extra passes
RETRY_BEFORE_S, RETRY_AFTER_S = 0.75, 0.40
MAX_RETRY_FRAMES = 420
CONTINUE_MAX_STEP = 0.12    # leg lengths the average joint may move between frames and still be the same body
# The pose model guesses depth, and now and then turns the trunk front to back for a frame, which no picture shows.
# The prior places the hip and shoulder lines within 21 degrees in 99% of frames on pitchers it has not seen.
DEPTH_FLIP_DEG = 45.0
SAME_BODY_MAX_OFF = 0.35    # leg lengths between the pelvis of two passes that follow the same person
SURE_VISIBILITY = 0.7       # an arm this clearly seen may differ from the prior...
HANDS_APART = 0.35          # ...if its hand is not on the other one (leg lengths)...
SMOOTH_RESIDUAL_SPEED = 9.0  # ...and it moves away from the prior no faster than this (leg lengths/s)
HIPS_MP = (23, 24)
FOOT_OF_ANKLE = {27: (29, 31), 28: (30, 32)}
HAND_OF_WRIST = {15: (17, 19, 21), 16: (18, 20, 22)}
CORE_MP = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def _leg_px(image: np.ndarray) -> float:
    """90th percentile of the projected leg length (the least foreshortened view), as preprocess measures it."""
    def seg(a, b):
        return np.linalg.norm(image[:, a] - image[:, b], axis=1)
    v = np.concatenate([seg(23, 25) + seg(25, 27), seg(24, 26) + seg(26, 28)])
    v = v[np.isfinite(v)]
    return float(np.percentile(v, 90)) if v.size else float("nan")


@dataclass
class Reconstruction:
    image: np.ndarray            # (T, 33, 2)
    world: np.ndarray            # (T, 33, 3)
    visibility: np.ndarray       # (T, 33) of the samples actually used
    measured: np.ndarray         # (T, 33) bool: a believed measurement (False: reconstructed or missing)
    measured3: np.ndarray        # (T, 33) bool: its 3D position too (False as well where the depth was flipped)
    inside: np.ndarray           # (T,) samples covered by the prior
    fit: motion_prior.Fit


def _candidates(passes, idx, idx_other, hips, leg):
    """(C, T, 12, 2) positions in leg lengths relative to each pass's own pelvis, and their SDs; each pass as
    labelled, then with left and right exchanged."""
    cands, sds = [], []
    for (image, _, vis), hip in zip(passes, hips):
        for k, ids in enumerate((idx, idx_other)):
            c = (image[:, ids] - hip[:, None]) / leg
            v = vis[:, ids]
            floor = np.full(12, BODY_VISIBILITY)
            floor[[1, 2, 4, 5]] = ARM_VISIBILITY
            c[v < floor] = np.nan
            cands.append(c)
            sds.append(np.broadcast_to(JOINT_SD * (MIRROR_SD if k else 1.0), c.shape[:2]))
    return np.array(cands), np.array(sds)


def _hip_tracks(passes, t: np.ndarray, leg: float) -> list[np.ndarray]:
    """Pelvis of each pass, blank where an extra pass is on somebody else: farther from the first pass's pelvis (on
    frames that one tracks steadily, interpolated in between) than the pelvis can be off within one body."""
    mids = [(im[:, HIPS_MP[0]] + im[:, HIPS_MP[1]]) / 2.0 for im, _, _ in passes]
    out = [mids[0]]
    if len(mids) > 1:
        first = mids[0].copy()
        first[_collapsed(passes[0][0], leg)] = np.nan
        path = fill_gaps(first, t, np.inf)
        for mid in mids[1:]:
            off = np.linalg.norm(mid - path, axis=1) / leg
            both = np.isfinite(off) & np.isfinite(first).all(axis=1)
            other_person = both.sum() >= 5 and np.median(off[both]) > SAME_BODY_MAX_OFF
            out.append(np.where((other_person | (off > 2 * SAME_BODY_MAX_OFF))[:, None], np.nan, mid))
    return out


def reconstruct(prior: MotionPrior | None, t: np.ndarray, passes: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
                idx: list[int], idx_other: list[int], mirrored: bool,
                event_guess: float | None = None) -> Reconstruction | None:
    """`passes`: (image (T,33,2) px, world (T,33,3), visibility (T,33)) of each pose pass on the same frames, the
    first one the primary. `idx`: MediaPipe landmark of each of the prior's 12 joints; `idx_other` the same with
    left and right exchanged. None when there is no prior or the clip does not follow it."""
    if prior is None:
        return None
    leg = _leg_px(passes[0][0]) if len(passes) == 1 else float(np.nanmedian([_leg_px(p[0]) for p in passes]))
    if not np.isfinite(leg) or leg <= 0:
        return None
    hips = _hip_tracks(passes, t, leg)
    cands, sds = _candidates(passes, idx, idx_other, hips, leg)
    fit = motion_prior.fit(prior, t, cands, sds, mirrored, event_guess)
    if fit is None or not fit.reliable:
        return None
    _keep_smooth_arms(fit, t, cands, passes, idx)
    # the pelvis of the pass that was used, bridged over frames in which hardly anything was believed
    believed = (fit.choice >= 0).sum(axis=1) >= MIN_BODY_JOINTS
    hip = np.full((len(t), 2), np.nan)
    for f in range(len(t)):
        c = fit.choice[f, 6:]
        if not fit.inside[f]:
            hip[f] = hips[0][f]
        elif believed[f] and (c >= 0).any():
            hip[f] = hips[int(c[c >= 0][0]) // 2][f]
    hip = fill_gaps(hip, t, 0.35)

    n = len(t)
    image, world, vis = (np.array(a, copy=True) for a in passes[0])
    measured = np.isfinite(image).all(axis=-1)
    ins = np.flatnonzero(fit.inside)
    maps = (idx, idx_other)
    # take every believed sample from the pass and labelling that was chosen for it
    for j, target in enumerate(idx):
        extras = FOOT_OF_ANKLE.get(target, ()) + HAND_OF_WRIST.get(target, ())
        for f in ins:
            c = fit.choice[f, j]
            if c < 0:
                for k in (target,) + extras:
                    image[f, k] = np.nan
                    world[f, k] = np.nan
                    measured[f, k] = False
                    vis[f, k] = 0.0
                continue
            src = passes[c // 2]
            origin = maps[c % 2][j]
            src_extra = FOOT_OF_ANKLE.get(origin, ()) + HAND_OF_WRIST.get(origin, ())
            for k, o in zip((target,) + extras, (origin,) + src_extra):
                image[f, k], world[f, k], vis[f, k] = src[0][f, o], src[1][f, o], src[2][f, o]
                measured[f, k] = np.isfinite(src[0][f, o]).all()

    # fill the rest: the prior plus the athlete's own deviation from it next to the gap
    a = np.vstack([camera_matrix(fit.yaw_deg, mirrored), camera_depth(fit.yaw_deg, mirrored)])     # x right, y down, z away
    pred_cam = fit.pred3 @ a.T
    world_leg = _world_leg(world, idx)
    measured3 = measured.copy()
    for (a_, b_), chain in (((3, 0), range(0, 6)), ((9, 6), range(6, 12))):
        flipped = fit.inside & (_turn_between(world[:, idx[b_]] - world[:, idx[a_]], pred_cam[:, b_] - pred_cam[:, a_]) > DEPTH_FLIP_DEG)
        measured3[np.ix_(flipped, [idx[j] for j in chain])] = False
    for j, target in enumerate(idx):
        have = np.zeros(n, dtype=bool)
        have[ins] = measured[ins, target]
        lost = fit.inside & ~have
        if lost.any():
            obs = np.where(have[:, None], (image[:, target] - hip) / leg, np.nan)
            px = carry_residual(t, obs, fit.pred[:, j]) * leg + hip
            image[lost, target] = px[lost]
        have = have & measured3[:, target]
        lost = fit.inside & ~have
        if lost.any() and np.isfinite(world_leg):
            obs3 = np.where(have[:, None], world[:, target] / world_leg, np.nan)
            world[lost, target] = (carry_residual(t, obs3, pred_cam[:, j], prior_sd=0.15) * world_leg)[lost]
    _hold_bone_lengths(world, measured3, idx, fit.inside)
    return Reconstruction(image=image, world=world, visibility=vis, measured=measured, measured3=measured3, inside=fit.inside, fit=fit)


def locate_event(prior: MotionPrior, t: np.ndarray, track: PoseTrack, idx: list[int], idx_other: list[int],
                 mirrored: bool) -> tuple[float | None, float]:
    """Where in a clip the pitch or swing is (seconds, score; lower is better), even when it is tracked too badly
    to reconstruct: that is the clip that needs the extra passes, and they need to know where to look."""
    leg = _leg_px(track.image)
    if not np.isfinite(leg) or leg <= 0:
        return None, float("inf")
    passes = [(track.image, track.world, track.visibility)]
    cands, sds = _candidates(passes, idx, idx_other, _hip_tracks(passes, t, leg), leg)
    return motion_prior.locate(prior, t, cands, sds, mirrored)[:2]


def _keep_smooth_arms(fit: motion_prior.Fit, t: np.ndarray, cands: np.ndarray, passes, idx: list[int]) -> None:
    """Give back arm samples that were rejected only for being unlike the lab athletes (in place). A submarine
    delivery is far from the prior, but it gets there smoothly from frames that were accepted, seen with high
    confidence and away from the other hand; a wrist that jumped to the glove or the trunk did not."""
    image, _, vis = passes[0]
    with np.errstate(invalid="ignore"):
        resid = cands[0] - fit.pred
    for elbow, wrist, other in ((1, 2, 5), (4, 5, 2)):
        sure = vis[:, [idx[elbow], idx[wrist]]].min(axis=1) >= SURE_VISIBILITY
        with np.errstate(invalid="ignore"):
            apart = np.linalg.norm(cands[0][:, wrist] - cands[0][:, other], axis=1) > HANDS_APART
        kept = (fit.choice[:, [elbow, wrist]] == 0).all(axis=1)
        for order in (range(1, len(t)), range(len(t) - 2, -1, -1)):
            step = 1 if order.step > 0 else -1
            for f in order:
                g = f - step
                if kept[f] or not kept[g] or not (fit.inside[f] and sure[f] and apart[f]):
                    continue
                change = np.linalg.norm(resid[f, [elbow, wrist]] - resid[g, [elbow, wrist]], axis=1)
                if np.isfinite(change).all() and change.max() < max(SMOOTH_RESIDUAL_SPEED * abs(t[f] - t[g]), 0.05):
                    kept[f] = True
                    for j in (elbow, wrist):
                        fit.choice[f, j] = 0
                        fit.observed[f, j] = cands[0][f, j]


def _turn_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle in degrees between the horizontal directions of two (T, 3) camera-axes vectors (0 where unknown)."""
    d = np.degrees(np.arctan2(a[:, 2], a[:, 0]) - np.arctan2(b[:, 2], b[:, 0]))
    return np.nan_to_num(np.abs((d + 180.0) % 360.0 - 180.0))


def _world_leg(world: np.ndarray, idx: list[int]) -> float:
    def seg(a, b):
        return np.linalg.norm(world[:, idx[a]] - world[:, idx[b]], axis=1)
    v = np.concatenate([seg(6, 7) + seg(7, 8), seg(9, 10) + seg(10, 11)])
    v = v[np.isfinite(v)]
    return float(np.median(v)) if v.size else float("nan")


def _hold_bone_lengths(world: np.ndarray, measured: np.ndarray, idx: list[int], inside: np.ndarray) -> None:
    """Put reconstructed elbows, wrists, knees and ankles at the athlete's own limb lengths (3D only)."""
    for a, b in ((0, 1), (1, 2), (3, 4), (4, 5), (6, 7), (7, 8), (9, 10), (10, 11)):
        ia, ib = idx[a], idx[b]
        d = world[:, ib] - world[:, ia]
        length = np.linalg.norm(d, axis=1)
        good = measured[:, ia] & measured[:, ib] & np.isfinite(length)
        if good.sum() < 5:
            continue
        fix = inside & ~measured[:, ib] & np.isfinite(length) & (length > 1e-6)
        world[fix, ib] = world[fix, ia] + d[fix] / length[fix, None] * np.median(length[good])


PRIOR_FILE = "motion_prior.npz"      # in each reference directory, built by the build_reference scripts


def apply(prior: MotionPrior | None, t: np.ndarray, track: PoseTrack, image: np.ndarray, world: np.ndarray,
          idx: list[int], idx_other: list[int], mirrored: bool,
          rec: Reconstruction | None = None, event_guess: float | None = None) -> Reconstruction | None:
    """Replace the part of the cleaned-up `image` and `world` (edited in place) that the prior covers with the
    reconstruction from all pose passes (`rec` if it was already made). Outside it, frames whose skeleton
    collapsed are only blanked."""
    leg = _leg_px(track.image)
    folded = _collapsed(track.image, leg) & track.detected if np.isfinite(leg) else np.zeros(len(t), dtype=bool)
    passes = [(p.image, p.world, p.visibility) for p in (track, *track.extra)]
    if rec is None:
        rec = reconstruct(prior, t, passes, idx, idx_other, mirrored, event_guess)
    outside = folded if rec is None else folded & ~rec.inside
    image[outside] = np.nan
    world[outside] = np.nan
    if rec is not None:
        body = [k for k in range(11, 33)]
        if track.extra:
            _continue_outside(rec, passes, image, world, idx, idx_other, leg)
        for dst, src in ((image, rec.image), (world, rec.world)):
            sel = np.ix_(rec.inside, body)
            smooth = median3(src)                       # one-frame jumps of measured landmarks
            known = rec.measured if dst is image else rec.measured3
            smooth[~known] = src[~known]
            dst[sel] = smooth[sel]
    return rec


def median3(x: np.ndarray) -> np.ndarray:
    """Running 3-sample median along time (NaN-aware): removes one-frame outliers, keeps edges."""
    out = np.array(x, dtype=float, copy=True)
    if len(x) >= 3:
        stack = np.stack([x[:-2], x[1:-1], x[2:]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(stack, axis=0)
        out[1:-1] = np.where(np.isfinite(x[1:-1]), med, x[1:-1])
    return out


def _continue_outside(rec: Reconstruction, passes, image: np.ndarray, world: np.ndarray, idx: list[int],
                      idx_other: list[int], leg: float) -> None:
    """Before and after the stretch the prior covers, follow the body frame by frame from its edge: take the pass
    and labelling nearest to the last accepted frame, or blank the frame when none of them is the same body. Only
    for clips that needed the extra passes - there the first pass alone is not to be trusted here either."""
    inside = np.flatnonzero(rec.inside)
    if inside.size == 0:
        return
    order = [i for pair in ((11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28),
                            (29, 30), (31, 32)) for i in pair]
    swapped = np.arange(33)
    for a, b in zip(order[::2], order[1::2]):
        swapped[[a, b]] = b, a
    seen = np.any([p[2].any(axis=1) for p in passes[1:]], axis=0)       # the stretch the extra passes cover
    for edge, step in ((inside[-1], 1), (inside[0], -1)):
        last, gap, f = rec.image[edge, idx], 0, edge + step
        while 0 <= f < len(image) and seen[f]:
            best, limit = None, CONTINUE_MAX_STEP * leg * (1 + 0.5 * min(gap, 4))
            for im, wo, vis in passes:
                for perm in (np.arange(33), swapped):
                    d = np.linalg.norm(im[f, perm][idx] - last, axis=1)
                    if np.isfinite(d).sum() >= MIN_BODY_JOINTS and np.nanmean(d) < limit:
                        limit, best = float(np.nanmean(d)), (im, wo, vis, perm)
            if best is None:
                image[f], world[f], gap = np.nan, np.nan, gap + 1
            else:
                im, wo, vis, perm = best
                low = vis[f, perm] < BODY_VISIBILITY
                image[f], world[f] = im[f, perm], wo[f, perm]
                last, gap = np.where(np.isfinite(im[f, perm][idx]), im[f, perm][idx], last), 0
                image[f, low], world[f, low] = np.nan, np.nan
            f += step


def summary(rec: Reconstruction | None, track: PoseTrack, sel: np.ndarray, limbs: dict[str, list[int]]) -> dict:
    """What the result page says about the tracking: passes run and, per limb, frames filled in over `sel`."""
    out = {"pose_passes": 1 + len(track.extra), "prior_used": rec is not None}
    if rec is not None:
        out |= {"prior_misfit": round(rec.fit.rms, 3), "camera_yaw_deg": round(rec.fit.yaw_deg, 1),
                "event_s": round(rec.fit.event_t, 4), "tempo": round(rec.fit.tempo, 2),
                "reconstructed_frames": {k: int((sel & rec.inside & ~rec.measured[:, v].all(axis=1)).sum())
                                         for k, v in limbs.items()}}
    return out


# ------------------------------------------------------------------------------------------ extra passes
def _collapsed(image: np.ndarray, leg: float) -> np.ndarray:
    """Frames whose legs are both far too short for the athlete: the skeleton has folded up on some detail."""
    def seg(a, b):
        return np.linalg.norm(image[:, a] - image[:, b], axis=1)
    legs = np.fmax(seg(23, 25) + seg(25, 27), seg(24, 26) + seg(26, 28))
    with np.errstate(invalid="ignore"):
        return legs < 0.55 * leg


def badly_tracked(track: PoseTrack, t: np.ndarray | None = None) -> np.ndarray:
    """Frames where a limb is missing, guessed, or the skeleton collapsed. `t`: real time of the frames, when the
    clip plays slowed down."""
    t = track.t if t is None else t
    vis = track.visibility
    leg = _leg_px(track.image)
    bad = ~track.detected | (vis[:, [23, 24, 25, 26, 27, 28]].min(axis=1) < BODY_VISIBILITY)
    # the arm farther from the camera is often hidden, which no second pass can change: count the clearer arm
    arms = np.maximum(vis[:, [13, 15]].min(axis=1), vis[:, [14, 16]].min(axis=1))
    bad |= arms < ARM_VISIBILITY
    if np.isfinite(leg):
        bad |= _collapsed(track.image, leg)
        for w in (15, 16):          # a hand jumping further than any hand can move
            hip = (track.image[:, 23] + track.image[:, 24]) / 2.0
            rel = (track.image[:, w] - hip) / leg
            dt = np.diff(t, prepend=t[0] - np.median(np.diff(t)))
            step = np.linalg.norm(np.diff(rel, axis=0, prepend=rel[:1]), axis=1)
            with np.errstate(invalid="ignore"):
                bad |= step > np.maximum(MAX_HAND_SPEED * dt, 0.15)
    return bad


MAX_HAND_SPEED = 30.0       # leg lengths/s relative to the pelvis; the fastest Driveline hands reach about 25


def _brighten(frame: np.ndarray, lut: np.ndarray | None) -> np.ndarray:
    return frame if lut is None else cv2.LUT(frame, lut)


def _gamma_lut(frame: np.ndarray, box) -> np.ndarray | None:
    """Gamma that lifts a dark athlete to mid-grey; None when the picture is bright enough."""
    x0, y0, x1, y1 = box
    grey = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    level = float(np.mean(grey)) / 255.0
    if level >= 0.40:
        return None
    gamma = float(np.clip(np.log(0.45) / np.log(max(level, 0.02)), 0.40, 1.0))
    return (255.0 * (np.arange(256) / 255.0) ** gamma).astype(np.uint8)


def extra_passes(path: Path, track: PoseTrack, event_t: float | None, variant: str, max_side: int,
                 start_s: float | None, end_s: float | None, t: np.ndarray | None = None,
                 progress: Callable[[float], None] = lambda f: None) -> list[PoseTrack]:
    """Second and third opinions for the frames around `event_t` (seconds on the clock `t`, default the track's
    own) when they are badly tracked; [] when the first pass is good enough. Each returned track covers all of
    `track`'s frames, undetected outside the stretch that was re-run."""
    clock = track.t - track.t[0] if t is None else t
    bad = badly_tracked(track, clock)
    if event_t is None:
        if not bad.any():
            return []
        event_t = float(np.median(clock[bad]))
    core = (clock >= event_t - 0.30) & (clock <= event_t + 0.18)
    if not core.any() or bad[core].mean() < RETRY_BAD_FRACTION:
        return []
    sel = np.flatnonzero((clock >= event_t - RETRY_BEFORE_S) & (clock <= event_t + RETRY_AFTER_S))
    if sel.size > MAX_RETRY_FRAMES:
        near = np.argsort(np.abs(clock[sel] - (event_t - 0.1)))[:MAX_RETRY_FRAMES]
        sel = np.sort(sel[near])
    good = sel[~bad[sel]]
    pts = track.image[good if good.size >= 5 else sel][:, CORE_MP].reshape(-1, 2)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 20:
        return []
    lo, hi = np.percentile(pts, 1, axis=0), np.percentile(pts, 99, axis=0)
    pad = 0.35 * float(max(hi - lo))
    x0, y0 = (int(max(0, v)) for v in lo - pad)
    x1, y1 = int(min(track.width, hi[0] + pad)), int(min(track.height, hi[1] + pad))
    if x1 - x0 < 64 or y1 - y0 < 64:
        return []
    want = {int(track.frame_index[k]): int(k) for k in sel}
    last = max(want)
    crops: list[tuple[int, np.ndarray]] = []
    lut, first = None, True
    for i, _, frame in iter_frames(path, max_side=max_side, start_s=start_s, end_s=end_s):
        if i in want:
            if first:
                lut, first = _gamma_lut(frame, (x0, y0, x1, y1)), False
            crops.append((want[i], _brighten(frame[y0:y1, x0:x1], lut).copy()))
        if i >= last:
            break
    if len(crops) < 8:
        return []
    out = []
    dt = float(np.median(np.diff(track.t)))
    for r, ordered in enumerate((crops, crops[::-1])):
        got = estimate(((k, n * dt, img) for n, (k, img) in enumerate(ordered)), variant,
                       progress=lambda n, r=r: progress((r + n / len(crops)) / 2.0))
        full = PoseTrack(t=track.t, frame_index=track.frame_index, image=np.full_like(track.image, np.nan),
                         visibility=np.zeros_like(track.visibility), world=np.full_like(track.world, np.nan),
                         detected=np.zeros_like(track.detected), width=track.width, height=track.height)
        k = got.frame_index
        full.image[k] = got.image + np.array([x0, y0], dtype=float)
        full.visibility[k], full.world[k], full.detected[k] = got.visibility, got.world, got.detected
        out.append(full)
    log.info("re-ran the pose model on %d frames around the delivery (%.0f%% were badly tracked)",
             len(crops), 100 * bad[core].mean())
    return out
