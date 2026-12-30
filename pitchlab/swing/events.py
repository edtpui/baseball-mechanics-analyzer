"""Detection of the swing events used for every discrete metric.

  LIFT     peak lead-knee height in the stride (leg lift); missing when the knee barely rises (toe tap)
  LOAD     maximum hip coil: the most closed pelvis rotation before foot plant. Driveline's hitting
           point-of-interest metrics labelled "hs" are taken at this instant (pelvis rotation there matches
           their value with r = 0.99 on the lab data).
  FP       foot plant: the front foot is down flat, i.e. the lead ankle is back at the height where it sits
           planted at contact (on the lab data: within 5 mm, a median 11 ms before Driveline's fp_100
           force-plate event). The force-plate instant itself cannot be seen on video: hitters who land and
           shift their weight later keep the foot still while the force changes.
  CONTACT  ball contact

Order of detection:
  CONTACT  weighted mean of three independent timings, each unbiased after its calibrated offset:
             - the motion prior's (motion_prior.py), from the whole body, the same from every camera angle;
             - the hands' peak speed relative to the pelvis, about 60 ms before contact (they slow down while the
               bat whips through). Square side-on it is taken in the image, because MediaPipe's depth for fast
               hands is noisy; from anywhere else the hands also move along the line of sight and the image peak
               comes up to 90 ms off, so the 3D speed is used;
             - the peak shoulder-rotation speed, about 40 ms before contact.
           On held-out hitters, whole pipeline, the median error is 4-8 ms at 60-240 fps and 11 ms at 30 fps
           (p90 13-23 ms) from every side; off square the image hand peak alone is 20-28 ms out (p90 65-90). When
           the hands were not seen at their peak their speed is left out - it is reconstructed, not evidence - and
           contact is marked as estimated (6-11 ms, p90 17-22). Without the prior the other two do it.
  FP       after the lead foot's peak stride speed, the first frame at which it is slow - below a fraction of
           that peak - and side-on: back within a small height of its planted level; behind: within a small
           radius of its planted position (from behind, perspective turns travel toward the pitcher into
           image height).
  LOAD     minimum pelvis rotation between 0.8 s before contact and foot plant (needs the lab frame, so it is
           found after the provisional events have fixed the direction to the pitcher).
  LIFT     highest lead-knee point in the second before foot plant, reported when the knee drops at least
           `min_leg_lift` leg lengths from it before landing.
The constants are calibrated on simulated phone video by scripts/build_reference.py (separately for side-on
and behind views) and stored in the reference bundle; the defaults below are only used before it exists.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

DEFAULT_CALIBRATION = {
    "contact_method": "image",            # side-on; "3d" behind / in front of the hitter
    "contact_offset_s": 0.061,            # image: CONTACT = time of peak image hand speed + offset
    "contact_offset_hand3d_s": 0.060,     # 3d: CONTACT = time of peak 3D hand speed + offset
    "contact_offset_torso_s": 0.040,      # either: CONTACT = time of peak shoulder rotation speed + offset
    "fp_method": "height",                # side-on; "radius" behind / in front of the hitter
    "fp_speed_fraction": 0.3,             # FP: lead-foot speed below fraction x peak stride speed
    "fp_height": 0.015,                   # FP (height): ankle within this many leg lengths of its planted height
    "fp_plant_radius": 0.04,              # FP (radius): ankle within this many leg lengths of its planted position
    "fp_speed_fraction_behind": 0.3,
    "fp_plant_radius_behind": 0.04,
    "fp_to_contact_median_s": 0.117,      # Driveline medians, used only when an event cannot be found
    "load_to_contact_median_s": 0.267,
    "min_leg_lift": 0.06,                 # LIFT: knee must drop this many leg lengths from its peak to landing
}
EVENT_NAMES = ("lift", "load", "fp", "contact")
LOAD_WINDOW_S = 0.8
LIFT_WINDOW_S = 1.0
HINT_WEIGHT = 2.0            # weight of the prior's contact time; the hand and shoulder peaks have 1 each
HINT_WINDOW_S = (0.20, 0.10)  # the peaks are looked for this long before / after the prior's contact
CONTACT_AGREE_S = 0.06       # a hand timing further than this from the others is of something else
IMAGE_MAX_OFF_SQUARE_DEG = 12.0  # beyond this angle from square side-on, the hands are timed in 3D
CONTACT_ERROR_S = 0.01       # typical error of the contact time: closer to the end, the clip may not show contact
UNSEEN_MAX_S = 0.0125        # tracking lost for longer than this around the hands' peak hides the peak


def calib_for_view(calib: dict, view: str) -> dict:
    """The camera sees the hands and the foot in a different image plane from behind, so contact and foot
    plant use their own signals and constants."""
    c = {**DEFAULT_CALIBRATION, **calib}
    if view in ("behind", "front"):
        c["contact_method"] = "3d"
        c["fp_method"] = "radius"
        c["fp_speed_fraction"] = c["fp_speed_fraction_behind"]
        c["fp_plant_radius"] = c["fp_plant_radius_behind"]
    else:
        c["contact_method"] = "image"
        c["fp_method"] = "height"
    return c


@dataclass
class Events:
    fp: int
    contact: int
    load: int | None = None
    lift: int | None = None
    source: dict[str, str] = field(default_factory=dict)   # event -> auto | manual | estimated | missing
    notes: list[str] = field(default_factory=list)
    contact_in_clip: bool = True     # False: contact falls at or after the last frame, which stands in for it

    def as_dict(self) -> dict[str, int | None]:
        return {"lift": self.lift, "load": self.load, "fp": self.fp, "contact": self.contact}


def _nearest(t: np.ndarray, value: float) -> int:
    return int(np.argmin(np.abs(t - value)))


def _window(t: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.flatnonzero((t >= lo) & (t <= hi))


def _peak_time(t: np.ndarray, x: np.ndarray, near: np.ndarray) -> float | None:
    """Time of the maximum of x over the samples `near`, refined between samples with a parabola (at 30 fps the
    nearest frame alone is up to 17 ms off). None when nothing was tracked there."""
    x = np.where(near, x, np.nan)
    if not np.isfinite(x).any():
        return None
    i = int(np.nanargmax(x))
    if 0 < i < len(x) - 1 and np.isfinite(x[i - 1:i + 2]).all():
        curve = x[i - 1] - 2 * x[i] + x[i + 1]
        if curve < 0:
            return float(t[i] + 0.5 * (x[i - 1] - x[i + 1]) / curve * (t[i + 1] - t[i - 1]) / 2.0)
    return float(t[i])


class Contact(NamedTuple):
    time: float              # s, may lie beyond the last frame
    hand_peak: float         # s, time of peak hand speed (where it must have been when the hands were lost)
    seen: bool               # the hands were tracked at that peak


def _hands_seen(kin: dict, t: np.ndarray, centre: float) -> bool:
    valid = kin.get("hands_valid")
    near = np.abs(t - centre) <= 0.03
    if valid is None:
        return True
    dt = float(np.median(np.diff(t)))
    # a peak outside the clip was not seen either
    return bool(near.any()) and float((near & ~valid).sum()) * dt <= UNSEEN_MAX_S


def locate_contact(t: np.ndarray, kin: dict[str, np.ndarray], calib: dict) -> Contact:
    """When the bat meets the ball, from every signal that shows it (see the module docstring)."""
    image = calib.get("contact_method", "image") == "image" and \
        (kin.get("camera_off_square_deg") or 0.0) <= IMAGE_MAX_OFF_SQUARE_DEG
    offset = calib["contact_offset_s" if image else "contact_offset_hand3d_s"]
    speed = kin["hand_speed_img" if image else "hand_speed"]
    if not np.isfinite(speed).any():
        raise ValueError("the hands were never tracked")
    hint = kin.get("event_hint")
    # with contact located by the prior, only the speeds around the swing count: elsewhere in the clip a tracking
    # glitch or a practice waggle can be faster
    near = np.ones(len(t), dtype=bool) if hint is None else \
        (t >= hint - HINT_WINDOW_S[0]) & (t <= hint + HINT_WINDOW_S[1])
    # the turn direction is unknown before the lab frame is set (left-handers turn clockwise), so use |speed|
    turn = _peak_time(t, np.abs(kin["torso_rot_velo"]), near) if "torso_rot_velo" in kin else None
    body = [] if hint is None else [(HINT_WEIGHT, float(hint))]
    if turn is not None:
        by_turn = turn + calib["contact_offset_torso_s"]
        if hint is None or abs(by_turn - hint) <= CONTACT_AGREE_S:
            body.append((1.0, by_turn))

    def mean(parts: list[tuple[float, float]]) -> float:
        return sum(w * v for w, v in parts) / sum(w for w, _ in parts)

    peak = _peak_time(t, speed, near)
    if not body:
        return Contact(peak + offset, peak, _hands_seen(kin, t, peak))
    by_body = mean(body)
    if peak is None or abs(peak + offset - by_body) > CONTACT_AGREE_S or not _hands_seen(kin, t, peak) \
            or not _hands_seen(kin, t, by_body - offset):
        return Contact(by_body, by_body - offset, False)
    if hint is None and image:       # shoulder rotation alone is less exact than the hands seen square on
        return Contact(peak + offset, peak, True)
    return Contact(mean(body + [(1.0, peak + offset)]), peak, True)


def detect_contact(t: np.ndarray, kin: dict[str, np.ndarray], calib: dict) -> tuple[int, int]:
    """(contact_index, peak_hand_speed_index), see locate_contact."""
    c = locate_contact(t, kin, calib)
    return _nearest(t, c.time), _nearest(t, c.hand_peak)


def swing_hand_speed(t: np.ndarray, kin: dict[str, np.ndarray], contact: int, view: str) -> float:
    """Peak hand speed (leg lengths/s) through the swing: in the image side-on, in 3D from behind, where the
    image does not show it. Far below a hitter's in slow-motion clips played at their playback rate."""
    x = kin["hand_speed_img" if view == "side" else "hand_speed"][_window(t, t[contact] - 0.15, t[contact] + 0.05)]
    return float(np.nanmax(x)) if np.isfinite(x).any() else float("nan")


def detect_fp(t: np.ndarray, foot_speed: np.ndarray, foot_pos: np.ndarray, foot_height: np.ndarray, contact: int,
              calib: dict) -> int | None:
    """First sample after the lead foot's peak stride speed at which it is slower than `fp_speed_fraction` of
    that peak and back at its planted spot (median over the 50 ms before contact): within `fp_height` leg
    lengths of its planted height ("height" method) or within `fp_plant_radius` leg lengths of its planted
    position ("radius" method). `foot_pos` is the absolute ankle track divided by leg length and `foot_height`
    its upward component. None when no such sample exists."""
    planted_idx = _window(t, t[contact] - 0.05, t[contact])
    pos_ok = np.isfinite(foot_pos[planted_idx]).all(axis=1) if planted_idx.size else np.array([], bool)
    if not pos_ok.any():
        return None
    stride = _window(t, t[contact] - 0.6, t[contact] - 0.03)
    if stride.size == 0 or not np.isfinite(foot_speed[stride]).any():
        return None
    p = int(stride[np.nanargmax(foot_speed[stride])])
    if not np.isfinite(foot_speed[p]) or foot_speed[p] <= 0:
        return None
    thr = calib["fp_speed_fraction"] * foot_speed[p]
    if calib.get("fp_method", "radius") == "height":
        level = float(np.median(foot_height[planted_idx[pos_ok]]))
        for i in range(p + 1, contact):
            if np.isfinite(foot_speed[i]) and foot_speed[i] < thr and foot_height[i] - level < calib["fp_height"]:
                return i
        return None
    planted = np.median(foot_pos[planted_idx[pos_ok]], axis=0)
    dist = np.linalg.norm(foot_pos - planted, axis=1)
    radius = calib["fp_plant_radius"]
    for i in range(p + 1, contact):
        if not (np.isfinite(foot_speed[i]) and foot_speed[i] < thr and np.isfinite(dist[i])):
            continue
        if dist[i] < radius:
            return i
        nxt = dist[i + 1]
        if dist[i] < 2 * radius and np.isfinite(nxt) and nxt >= dist[i]:
            # closest approach to the planted spot: real pose jitter can keep a planted ankle a few
            # pixels outside the radius until long after it landed
            return i
    return None


def detect_load(t: np.ndarray, pelvis_rot: np.ndarray, contact: int, fp: int) -> int | None:
    """Most closed pelvis rotation between LOAD_WINDOW_S before contact and foot plant. A minimum on the
    first samples of the clip (the clip starts after the load) is not reported."""
    win = _window(t, t[contact] - LOAD_WINDOW_S, t[fp])
    if win.size < 3 or not np.isfinite(pelvis_rot[win]).any():
        return None
    i = int(win[np.nanargmin(pelvis_rot[win])])
    if i <= 2:
        return None
    if i == win[0] and np.isfinite(pelvis_rot[i - 1]) and pelvis_rot[i - 1] <= pelvis_rot[i]:
        return None
    return i


def detect_lift(t: np.ndarray, knee_height: np.ndarray, fp: int, min_lift: float) -> int | None:
    """Highest lead-knee position in the second before foot plant, when the knee then drops at least
    `min_lift` leg lengths before landing (otherwise there was no real leg lift). A maximum on the first
    samples of the clip is not reported."""
    win = _window(t, t[fp] - LIFT_WINDOW_S, t[fp] - 0.05)
    if win.size < 3 or not np.isfinite(knee_height[win]).any():
        return None
    i = int(win[np.nanargmax(knee_height[win])])
    if i <= 2:
        return None
    if i == win[0] and np.isfinite(knee_height[i - 1]) and knee_height[i - 1] >= knee_height[i]:
        return None
    after = knee_height[i:fp + 1]
    if not np.isfinite(after).any() or knee_height[i] - np.nanmin(after) < min_lift:
        return None
    return i


def detect_events(t: np.ndarray, kin: dict[str, np.ndarray], calib: dict | None = None,
                  fixed: dict[str, int] | None = None) -> Events:
    """All four events. `kin` needs the hand speeds (and shoulder rotation speed for the 3d contact method),
    foot_speed, foot_pos, foot_height and knee_height; the load is only searched for when pelvis_rot is present
    (lab-frame kinematics). Events in `fixed` (set by the user) are taken as they are and the others are found
    around them."""
    c = {**DEFAULT_CALIBRATION, **(calib or {})}
    fixed = fixed or {}
    notes: list[str] = []
    source = {k: "manual" if k in fixed else "auto" for k in EVENT_NAMES}
    in_clip = True

    if "contact" in fixed:
        contact = fixed["contact"]
        peak_t = t[contact] - c["contact_offset_s"]
    else:
        found = locate_contact(t, kin, c)
        contact, peak_t = _nearest(t, found.time), found.hand_peak
        in_clip = found.time <= t[-1] - CONTACT_ERROR_S
        valid = kin.get("hands_valid")
        if not found.seen or (valid is not None and not valid[max(0, contact - 1):contact + 2].any()):
            source["contact"] = "estimated"
            notes.append("The hands were blurred or untracked through the swing, so contact was timed from the turn of "
                         "the body and typical hitting mechanics (usually within 10-20 ms on simulated Driveline swings). "
                         "Check it on the video and correct it if needed. Filming at 120-240 fps fixes this.")
        if not in_clip:
            source["contact"] = "estimated"
            notes.append("The clip ends at or before contact, so the last frame stands in for it and the values at contact "
                         "are not reported.")
        elif t[-1] - t[contact] < 0.03:
            notes.append("Contact is at the very end of the clip; the swing may be cut off.")
    if peak_t - t[0] < 0.4:
        notes.append("Peak hand speed is within 0.4 s of the clip start; the clip may begin too late to show the "
                     "load and stride.")

    fp = fixed["fp"] if "fp" in fixed else \
        detect_fp(t, kin["foot_speed"], kin["foot_pos"], kin["foot_height"], contact, c)
    if fp is None:
        fp = _nearest(t, t[contact] - c["fp_to_contact_median_s"])
        source["fp"] = "estimated"
        notes.append("Lead-foot plant could not be detected; placed at the Driveline median "
                     f"{c['fp_to_contact_median_s'] * 1000:.0f} ms before contact.")
    if fp >= contact and "fp" not in fixed:
        fp = max(0, contact - 1)
        source["fp"] = "estimated"

    load = fixed.get("load")
    if load is not None:
        pass
    elif "pelvis_rot" in kin:
        load = detect_load(t, kin["pelvis_rot"], contact, fp)
        if load is None:
            source["load"] = "missing"
            notes.append("The load (maximum hip coil) is not in the clip; the clip seems to start after it, so "
                         "coil metrics are not reported.")
        elif load >= fp:
            load = None
            source["load"] = "missing"
    else:
        source["load"] = "missing"

    lift = fixed["lift"] if "lift" in fixed else detect_lift(t, kin["knee_height"], fp, c["min_leg_lift"])
    if lift is None:
        source["lift"] = "missing"
        notes.append("No leg lift was found (toe-tap or no-stride swing, or the clip starts after it).")
    return Events(fp=fp, contact=contact, load=load, lift=lift, source=source, notes=notes, contact_in_clip=in_clip)


def validate_order(ev: Events, n: int) -> None:
    """Raise ValueError if manually supplied events are out of range or out of order."""
    for name, v in ev.as_dict().items():
        if v is not None and not (0 <= v < n):
            raise ValueError(f"{name} frame {v} is outside 0..{n - 1}")
    if not (ev.fp < ev.contact):
        raise ValueError("foot plant must come before contact")
    if ev.load is not None and not (ev.load < ev.fp):
        raise ValueError("the load must come before foot plant")
    if ev.lift is not None and not (ev.lift < ev.fp):
        raise ValueError("the leg lift must come before foot plant")
