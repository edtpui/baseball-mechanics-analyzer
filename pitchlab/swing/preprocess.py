"""Turn raw MediaPipe output into a `Motion` in the right-hander-normalised lab frame.

Steps: low-visibility masking -> left/right swap repair -> one-frame spike removal -> batting-side
identification -> masking of blurred hand frames -> reconstruction of lost limbs by the motion prior -> gap
filling -> smoothing -> provisional contact / foot-plant detection (side-on signals first, 3D signals if the
stride shows a camera behind or in front) -> lab frame (heading from the camera when it is square, corrected
when it is measurably not; from the stride when marked as angled) -> mirroring of left-handed hitters.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import tracking
from ..motion_prior import load_prior
from ..tracking import median3
from .config import REFERENCE_DIR
from .events import DEFAULT_CALIBRATION, calib_for_view, detect_contact, detect_fp
from .kinematics import Motion, kinematics
from ..pose import PoseTrack
from .signals import CUTOFF_ARM_HZ, CUTOFF_BODY_HZ, fill_gaps, lowpass, max_gap_s, smooth_skeleton, unwrap_deg
from .skeleton import (J, MP, MP_ARM_INDICES, MP_ARM_PAIRS, MP_LEG_PAIRS, leg_length, leg_length_projected,
                       mediapipe_indices, mirror_y, scale_window)

VISIBILITY_MIN = 0.3
HANDS_TRUST_VISIBILITY = 0.6  # wrists/elbows below this are treated as missing (motion blur, bat occlusion)
HANDS_FALLBACK_VISIBILITY = 0.5   # ...lowered to this when the hands rarely reach 0.6 during the swing
HANDS_TRUSTED_FRACTION_MIN = 0.5  # "rarely": in fewer than this share of the swing's detected frames
PEAK_AGREE_S = 0.06           # image and 3D hand-speed peaks further apart than this: the 3D one is the swing
PEAK_TO_CONTACT_S = 0.06      # typical time from peak hand speed to contact
SWAP_RATIO = 0.5              # swap when the crossed assignment is this much closer to the previous frame
SWAP_MAX_GAP_FRAMES = 3       # never judge a swap against a reference frame older than this
MIN_FRAMES = 30
SHOULDERS_MP = (11, 12)
ARM_DECISION_PAIRS = [(13, 14), (15, 16)]   # elbows, wrists
HAND_MP = [13, 14, 15, 16]                  # both elbows and wrists
SIDE_ROTATION_MIN_DEG = 60.0  # net hip + shoulder turn through the swing that makes the batting side certain
# How far off square the camera really is, is known to about 4 deg (median; 8 deg at p90) from the body's motion.
# Within WARN the user's "square" is the better guess (2 deg error); beyond it the measured angle is used, which
# brings a 15 deg error of every rotation angle down to about 4; beyond ANGLED those angles are not reported.
OFF_SQUARE_WARN_DEG = 12.0
OFF_SQUARE_ANGLED_DEG = 20.0
SWING_WINDOW_S = (0.30, 0.06)  # around peak hand speed: from the load to just after contact

# camera coordinates (x right, y down, z away) -> provisional z-up frame (x right, y away, z up)
CAM_TO_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


class PreprocessError(ValueError):
    """The clip cannot be analysed (no person, too short, swing not visible...)."""


@dataclass
class Prepared:
    motion: Motion
    bats: str                       # batting side used for the analysis
    bats_detected: str              # what the body rotation in the video shows
    camera_view: str                # side | behind | front
    heading_known: bool
    image_smooth: np.ndarray        # (T, 33, 2) repaired + smoothed pixel landmarks for drawing
    frame_index: np.ndarray         # (T,) decoded-video frame index of each sample
    quality: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    measured: np.ndarray | None = None   # (T, 33) False where a landmark was reconstructed, not seen
    measured3: np.ndarray | None = None  # (T, 33) the same for its 3D position (False also where the depth was flipped)


def _swap_pairs(arr: np.ndarray, f: int, pairs: list[tuple[int, int]]) -> None:
    for a, b in pairs:
        arr[f, [a, b]] = arr[f, [b, a]]


def _cost(image: np.ndarray, f: int, g: int, pairs) -> tuple[float, float]:
    """(keep, cross) assignment cost of frame f against reference frame g for left/right pairs."""
    left = image[f, [p[0] for p in pairs]]
    right = image[f, [p[1] for p in pairs]]
    pl, pr = image[g, [p[0] for p in pairs]], image[g, [p[1] for p in pairs]]
    keep = np.linalg.norm(left - pl, axis=1).sum() + np.linalg.norm(right - pr, axis=1).sum()
    cross = np.linalg.norm(left - pr, axis=1).sum() + np.linalg.norm(right - pl, axis=1).sum()
    return float(keep), float(cross)


def repair_swaps(image: np.ndarray, world: np.ndarray, vis: np.ndarray) -> dict[str, np.ndarray]:
    """In-place repair of frames where MediaPipe labelled the left limb as the right one and vice versa.
    Returns, for "legs" and "arms", a per-frame mask of the frames that were swapped.

    Each frame is judged only against the previous judged frame, and only if that frame is at most
    SWAP_MAX_GAP_FRAMES old. Arms are judged on elbows and wrists, only when all four are confidently
    tracked, and a swap also needs the elbows to agree: both hands sit together on the bat, so the wrists
    alone cannot tell the arms apart, but a real MediaPipe swap moves the whole arm."""
    swapped = {}
    groups = (
        ("legs", MP_LEG_PAIRS, MP_LEG_PAIRS, 0.0),
        ("arms", MP_ARM_PAIRS, ARM_DECISION_PAIRS, HANDS_TRUST_VISIBILITY),
    )
    for name, pairs, decide, min_vis in groups:
        idx = [i for p in decide for i in p]
        mask = np.zeros(len(image), dtype=bool)
        prev = None
        for f in range(len(image)):
            if not np.isfinite(image[f, idx]).all() or (min_vis and vis[f, idx].min() < min_vis):
                continue
            if prev is not None and f - prev <= SWAP_MAX_GAP_FRAMES:
                shoulders = np.isfinite(image[[prev, f]][:, SHOULDERS_MP]).all()
                keep, cross = _cost(image, f, prev, decide)
                swap = cross < SWAP_RATIO * keep
                if swap and name == "arms":
                    ke, ce = _cost(image, f, prev, decide[:1])
                    swap = ce < ke
                if swap:
                    for arr in (image, world, vis):
                        _swap_pairs(arr, f, pairs)
                    mask[f] = True
                    if name == "legs" and shoulders:
                        # a mirrored body has its shoulders exchanged along with the hips: leaving them put the
                        # hips and shoulders 180 degrees apart
                        k, c = _cost(image, f, prev, [SHOULDERS_MP])
                        if c < k:
                            for arr in (image, world, vis):
                                _swap_pairs(arr, f, [SHOULDERS_MP])
            prev = f
        swapped[name] = mask
    return swapped


def trusted_hand_frames(conf: np.ndarray, finite: np.ndarray, legs_swapped: np.ndarray, detected: np.ndarray,
                        swing: np.ndarray) -> tuple[np.ndarray, float]:
    """Frames whose hands and elbows can be trusted, and the confidence threshold used (the pitching
    analyzer's rule, preprocess.trusted_arm_frames).

    - The least confident of the four landmarks must reach HANDS_TRUST_VISIBILITY. When fewer than
      HANDS_TRUSTED_FRACTION_MIN of the swing's detected frames do (dim light, netting), the lower
      HANDS_FALLBACK_VISIBILITY applies; the worst frames are still guesses and are still dropped.
    - Frames on which the legs had to be swapped back are dropped: the whole body was mirrored there, and the
      arm labels cannot be repaired the same way.
    - A lone confident frame between low-confidence ones is dropped: in a blurred stretch the pose model now
      and then puts the hands on the torso with high confidence for a single frame."""
    judged = swing & detected
    threshold = HANDS_TRUST_VISIBILITY
    if judged.any() and np.mean(conf[judged] >= threshold) < HANDS_TRUSTED_FRACTION_MIN:
        threshold = HANDS_FALLBACK_VISIBILITY
    ok = (conf >= threshold) & finite
    lone = ok[1:-1] & ~ok[:-2] & ~ok[2:]
    ok[1:-1][lone] = False
    return ok & ~legs_swapped, threshold


def swing_time(image: np.ndarray, world: np.ndarray, t: np.ndarray, fps: float) -> float:
    """Rough time of the swing: the peak speed of the hands relative to the pelvis. The tracks are smoothed
    first - at 240 fps raw joint jitter differentiates to speeds that rival the hands'. The image is used when
    the 3D hands agree with it; when they do not, the camera is usually behind or in front of the hitter, where
    the hands travel along the line of sight and only the 3D track shows the swing."""
    def peak(hands: np.ndarray, hip: np.ndarray) -> float | None:
        rel = lowpass(hands - hip, fps, CUTOFF_ARM_HZ, t)
        speed = np.linalg.norm(np.gradient(rel, t, axis=0), axis=-1)
        return float(t[int(np.nanargmax(speed))]) if np.isfinite(speed).any() else None

    def mid(x: np.ndarray, joint: str) -> np.ndarray:
        return (x[:, MP[f"l_{joint}"]] + x[:, MP[f"r_{joint}"]]) / 2.0

    seen, deep = (peak(mid(x, "wrist"), mid(x, "hip")) for x in (image, world))
    if seen is None and deep is None:
        raise PreprocessError("the hands were never tracked")
    if seen is None or (deep is not None and abs(seen - deep) > PEAK_AGREE_S):
        return deep
    return seen


def _leg_length_px(img_c: dict[str, np.ndarray], sel: np.ndarray) -> float:
    legs = [img_c[k] for k in ("rear_hip", "rear_knee", "rear_ankle", "lead_hip", "lead_knee", "lead_ankle")]
    for frames in (sel, None):          # the whole clip when the legs are not visible in the swing itself
        try:
            return leg_length_projected(*legs, sel=frames)
        except ValueError as exc:
            failure = exc
    raise PreprocessError("the legs were never visible") from failure


def _net_yaw(world_up: np.ndarray, a: int, b: int, t: np.ndarray, fps: float, sel: np.ndarray) -> float:
    """Net change (deg) of the horizontal direction of landmark b - landmark a over the samples `sel`.
    Counter-clockwise seen from above is positive. The direction of turn does not depend on which end of
    the line is which, so it survives left/right label swaps."""
    v = world_up[:, b] - world_up[:, a]
    yaw = unwrap_deg(np.degrees(np.arctan2(v[:, 1], v[:, 0])))
    yaw = lowpass(yaw, fps, 6.0, t)
    ok = sel & np.isfinite(yaw)
    if ok.sum() < 3:
        return 0.0
    idx = np.flatnonzero(ok)
    return float(yaw[idx[-1]] - yaw[idx[0]])


def detect_batting_side(world: np.ndarray, image: np.ndarray, t: np.ndarray, fps: float,
                        peak_t: float) -> tuple[str, bool, float]:
    """(side, confident, net turn in degrees). A right-handed hitter turns counter-clockwise seen from above
    (from facing the plate toward the pitcher), a left-hander clockwise; the hips and shoulders turn ~100 deg
    each through the swing. If the turn is too small to trust, the striding foot decides (it is the lead foot:
    the left one for a right-handed hitter)."""
    world_up = world @ CAM_TO_UP.T
    sel = (t >= peak_t - SWING_WINDOW_S[0]) & (t <= peak_t + SWING_WINDOW_S[1])
    turn = (_net_yaw(world_up, MP["l_hip"], MP["r_hip"], t, fps, sel)
            + _net_yaw(world_up, MP["l_shoulder"], MP["r_shoulder"], t, fps, sel))
    if abs(turn) >= SIDE_ROTATION_MIN_DEG:
        return ("R" if turn > 0 else "L"), True, turn
    stride = (t >= peak_t - 0.8) & (t <= peak_t - 0.05)

    def travel(i: int) -> float:
        # smoothed: at high frame rates the raw track's jitter alone adds up to more than the stride
        d = np.linalg.norm(np.diff(lowpass(image[:, i], fps, 6.0, t)[stride], axis=0), axis=1)
        return float(np.nansum(d))

    left, right = travel(MP["l_ankle"]), travel(MP["r_ankle"])
    if max(left, right) < 1.0:           # pixels: neither foot moved
        return ("R" if turn >= 0 else "L"), False, turn
    return ("R" if left >= right else "L"), min(left, right) / max(left, right) < 0.6, turn


def _turn_deg(a: float, b: float = 0.0) -> float:
    """a - b as an angle in [-180, 180)."""
    return float((a - b + 180.0) % 360.0 - 180.0)


def prepare(track: PoseTrack, bats: str = "auto", alignment: str = "square",
            capture_fps: float | None = None, calib: dict | None = None,
            event_guess: float | None = None) -> Prepared:
    """`event_guess`: roughly when contact is (seconds), if it is already known; saves searching the whole clip."""
    if bats not in ("auto", "R", "L"):
        raise ValueError("bats must be auto, R or L")
    if alignment not in ("square", "angled"):
        raise ValueError("alignment must be square or angled")
    calib = {**DEFAULT_CALIBRATION, **(calib or {})}
    notes: list[str] = []
    n = len(track.t)
    if n < MIN_FRAMES:
        raise PreprocessError(f"only {n} frames - the clip is too short")
    if track.detected.mean() < 0.2:
        raise PreprocessError("no person was detected in most of the clip")

    if capture_fps:
        t = np.arange(n) / float(capture_fps)
    else:
        t = track.t - track.t[0]
    fps = 1.0 / float(np.median(np.diff(t)))

    image = track.image.copy()
    world = track.world.copy()
    vis = track.visibility.copy()
    low = vis < VISIBILITY_MIN
    image[low] = np.nan
    world[low] = np.nan
    swaps = repair_swaps(image, world, vis)
    world = median3(world)          # single-frame jumps from the pose model (depth especially)
    image = median3(image)

    peak_t = swing_time(image, world, t, fps)
    detected, confident, turn = detect_batting_side(world, image, t, fps, peak_t)
    used = detected
    if bats != "auto" and bats != detected:
        if not confident:
            used = bats      # weak evidence: trust the user
        else:
            notes.append(f"You selected {'right' if bats == 'R' else 'left'}-handed, but the body turns like a "
                         f"{'right' if detected == 'R' else 'left'}-handed hitter in the reconstructed pose (the pose "
                         "model may have mirrored the body). The swing was analysed as the video shows it.")
    elif bats == "auto" and not confident:
        notes.append("The batting side could not be determined reliably from the video; select it explicitly "
                     "if the analysis looks mirrored.")

    # Blurred hands (low landmark confidence around contact, or the bat hiding them): their positions are
    # guesses, so treat them as missing and bridge them instead.
    hands_valid, hands_threshold = trusted_hand_frames(
        track.visibility[:, HAND_MP].min(axis=1), np.isfinite(image[:, HAND_MP]).all(axis=(1, 2)),
        swaps["legs"], track.detected, np.abs(t - peak_t) <= 0.4)
    if hands_threshold < HANDS_TRUST_VISIBILITY:
        notes.append("The hands were tracked with low confidence throughout the swing (dim light or netting?); "
                     "hand and arm metrics may be unreliable.")
    image[np.ix_(~hands_valid, MP_ARM_INDICES)] = np.nan
    world[np.ix_(~hands_valid, MP_ARM_INDICES)] = np.nan

    # around the swing, the motion prior chooses between pose passes, rejects misplaced body parts and fills in
    # the lost ones (pitchlab/tracking.py); without it gaps are bridged below
    idx = mediapipe_indices(used)
    rec = tracking.apply(load_prior(REFERENCE_DIR / tracking.PRIOR_FILE), t, track, image, world, idx,
                         mediapipe_indices("L" if used == "R" else "R"), used == "L", event_guess=event_guess)
    measured = np.isfinite(image).all(axis=-1)
    if rec is not None:
        hands_valid = np.where(rec.inside, rec.measured[:, HAND_MP].all(axis=1), hands_valid)
        measured[rec.inside] = rec.measured[rec.inside]
    seen3 = measured.copy()
    if rec is not None:
        seen3[rec.inside] = rec.measured3[rec.inside]
    event_hint = None if rec is None else rec.fit.event_t
    # direction to the pitcher seen from above (0 = image right, 90 = away from the camera) by the motion prior
    prior_heading = None if rec is None else rec.fit.yaw_deg
    off_square = None if rec is None else abs((prior_heading + 45.0) % 90.0 - 45.0)

    max_gap = max_gap_s(fps)
    image = fill_gaps(image, t, max_gap)
    world = fill_gaps(world, t, max_gap)

    names = ("rear_shoulder", "rear_elbow", "rear_wrist", "lead_shoulder", "lead_elbow", "lead_wrist",
             "rear_hip", "rear_knee", "rear_ankle", "lead_hip", "lead_knee", "lead_ankle")
    pos_cam = world[:, idx]
    if not np.isfinite(pos_cam).any(axis=(1, 2)).any():
        raise PreprocessError("no usable 3D landmarks")
    pos_up = smooth_skeleton(pos_cam @ CAM_TO_UP.T, fps, t)

    img_c = {nm: image[:, i] for nm, i in zip(names, idx)}
    img_track = {
        "lead_ankle": img_c["lead_ankle"], "rear_ankle": img_c["rear_ankle"], "lead_knee": img_c["lead_knee"],
        "mid_hip": (img_c["rear_hip"] + img_c["lead_hip"]) / 2.0,
        "hands": (img_c["rear_wrist"] + img_c["lead_wrist"]) / 2.0,
    }
    img_track = {k: lowpass(v, fps, CUTOFF_ARM_HZ if k == "hands" else CUTOFF_BODY_HZ, t) for k, v in img_track.items()}
    scale_px = _leg_length_px(img_c, scale_window(t, peak_t + PEAK_TO_CONTACT_S if event_hint is None else event_hint))
    img_up = np.array([0.0, -1.0])

    # provisional events with rotation-invariant signals; the view decides which contact signal is right, and the
    # view comes from the stride at foot plant, so assume side-on first and redo the events if it is not
    prov = Motion(t=t, pos=pos_up, track=img_track, track_up=img_up, track_forward=None,
                  track_scale=scale_px, heading_known=False, fps=fps, hands_valid=hands_valid,
                  event_hint=event_hint, camera_off_square_deg=off_square)
    kin0 = kinematics(prov)

    def stride_at_plant(view_guess: str) -> tuple[np.ndarray, int, int]:
        c = calib_for_view(calib, view_guess)
        contact, _ = detect_contact(t, kin0, c)
        # the height test needs a side-on camera; until the view is confirmed use the planted radius
        c_fp = c if view_guess != "side" else {**c, "fp_method": "radius"}
        fp = detect_fp(t, kin0["foot_speed"], kin0["foot_pos"], kin0["foot_height"], contact, c_fp)
        if fp is None:
            fp = int(np.argmin(np.abs(t - (t[contact] - calib["fp_to_contact_median_s"]))))
        return pos_up[fp, J["lead_ankle"]] - pos_up[fp, J["rear_ankle"]], fp, contact

    def view_of(stride: np.ndarray) -> str:
        if abs(stride[0]) >= abs(stride[1]):
            return "side"
        return "behind" if stride[1] > 0 else "front"

    stride, fp, contact = stride_at_plant("side")
    if not np.isfinite(stride).all():
        raise PreprocessError("the feet are not visible at foot plant")
    view = view_of(stride)
    if view != "side":
        stride2, fp2, contact2 = stride_at_plant(view)
        if np.isfinite(stride2).all() and view_of(stride2) == view:
            stride, fp, contact = stride2, fp2, contact2
    sx, sy = stride[0], stride[1]
    square_deg = {"side": 0.0 if sx >= 0 else 180.0, "behind": 90.0, "front": -90.0}[view]
    stride_deg = float(np.degrees(np.arctan2(sy, sx)))
    # the camera's angle off square: the mean of what the stride and the whole motion say (hitters stride within
    # about 10 deg of the line to the pitcher; the two errors are independent)
    off = _turn_deg(stride_deg, square_deg)
    if prior_heading is not None and abs(_turn_deg(prior_heading, square_deg)) <= 60.0:
        off = (off + _turn_deg(prior_heading, square_deg)) / 2.0
    off_square = abs(off)
    heading_known = alignment == "square" and off_square <= OFF_SQUARE_ANGLED_DEG
    heading_measured = heading_known and off_square > OFF_SQUARE_WARN_DEG
    if alignment != "square":
        heading_deg = stride_deg
    else:
        heading_deg = square_deg + (off if off_square > OFF_SQUARE_WARN_DEG else 0.0)
    heading = np.array([np.cos(np.radians(heading_deg)), np.sin(np.radians(heading_deg)), 0.0])
    if heading_measured:
        notes.append(f"The camera looks about {off_square:.0f} degrees off square to the line to the pitcher. Hip and "
                     "shoulder rotation were corrected for it and their ratings lowered; stride direction is not "
                     "reported. Film square to that line, or mark the camera as angled.")
    elif alignment == "square" and not heading_known:
        notes.append(f"The camera looks about {off_square:.0f} degrees off square to the line to the pitcher, so the clip "
                     "was treated as filmed from an angle: stride direction and pelvis/shoulder rotation angles are "
                     "not reported.")
    z = np.array([0.0, 0.0, 1.0])
    y = np.cross(z, heading)
    R = np.stack([heading, y, z])
    pos_lab = pos_up @ R.T
    if used == "L":
        pos_lab = mirror_y(pos_lab)

    forward_img = None
    if view == "side":
        dx = img_track["lead_ankle"][fp, 0] - img_track["rear_ankle"][fp, 0]
        if np.isfinite(dx) and dx != 0:
            # movement toward the pitcher is foreshortened by the camera's angle
            slant = np.cos(np.radians(off)) if off_square > OFF_SQUARE_WARN_DEG else 1.0
            forward_img = np.array([np.sign(dx) / slant, 0.0])
    if view != "side":
        notes.append("Camera is behind or in front of the hitter: stride length and the forward move need a "
                     "side-on view and are not reported.")
    if alignment == "angled":
        notes.append("Camera marked as angled: stride direction and pelvis/shoulder rotation angles are not "
                     "reported; the line to the pitcher is taken from the stride.")

    motion = Motion(t=t, pos=pos_lab, track=img_track, track_up=img_up, track_forward=forward_img,
                    track_scale=scale_px, heading_known=heading_known, fps=fps, hands_valid=hands_valid,
                    event_hint=event_hint, camera_off_square_deg=off_square)

    image_smooth = lowpass(image, fps, CUTOFF_BODY_HZ, t)
    image_smooth[:, MP_ARM_INDICES] = lowpass(image[:, MP_ARM_INDICES], fps, CUTOFF_ARM_HZ, t)

    win = (t >= t[fp] - 0.4) & (t <= t[contact] + 0.1)
    lead_ankle_mp = MP[f"{'l' if used == 'R' else 'r'}_ankle"]
    key_vis = track.visibility[:, [MP["l_wrist"], MP["r_wrist"], lead_ankle_mp]]
    quality = {
        "frames": int(n),
        "fps_effective": fps,
        "pose_detected_fraction": float(track.detected.mean()),
        "pose_detected_fraction_window": float(track.detected[win].mean()) if win.any() else 0.0,
        "key_joint_visibility_window": float(np.nanmean(key_vis[win])) if win.any() else 0.0,
        "swaps_repaired": {k: int(v.sum()) for k, v in swaps.items()},
        "hands_trust_visibility": hands_threshold,
        "hands_untracked_frames_window": int((~hands_valid[win]).sum()),
        "camera_view": view,
        "camera_off_square_deg": off_square,
        "heading_measured": heading_measured,
        "leg_length_px": scale_px,
        "leg_length_world_m": leg_length(pos_lab),
        "batting_side_turn_deg": turn,
        "tracking": tracking.summary(rec, track, win, {"hands and elbows": HAND_MP, "legs": idx[6:]}),
    }
    for k in ("lead_ankle", "rear_ankle", "lead_knee", "mid_hip"):
        if not np.isfinite(img_track[k][win]).all():
            notes.append("Some lower-body landmarks are missing around foot plant; foot-plant timing and the "
                         "stride may be unreliable.")
            break
    return Prepared(motion=motion, bats=used, bats_detected=detected, camera_view=view,
                    heading_known=heading_known, image_smooth=image_smooth,
                    frame_index=track.frame_index, quality=quality, notes=notes, measured=measured, measured3=seen3)
