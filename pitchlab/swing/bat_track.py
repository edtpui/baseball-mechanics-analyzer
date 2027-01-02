"""From a clip to the bat's 3D path and its numbers: reads the frames around contact, finds the bat in them
(bat_detect), fits the 3D swing (bat), and describes it (bat_metrics). What was seen is kept in bat.npz, so a
corrected contact or a bat marked by hand only needs the fit again, not the video."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import bat_detect
from .bat import (DEFAULT_BAT_M, IN, MPS_TO_MPH, PRIOR_FILE, BatFit, BatObs, BatPrior, fit,
                  load_bat_prior)
from .bat_metrics import BY_KEY, KEYS, METRICS, bat_metrics, definitions, swing_start
from .config import REFERENCE_DIR
from .skeleton import MP
from ..video_io import iter_frames

log = logging.getLogger(__name__)

REFERENCE_FILE = "bat_reference.json"
BEFORE_S, AFTER_S = 0.31, 0.11        # frames read around the expected contact
BALL_S = (-0.004, 0.016)              # around contact the ball touches the barrel and blurs into it
HANDS_NEARER = 1.08                   # side-on, the hands at contact are this much closer to the lens than the body
DEFAULT_HEIGHT_M = 1.80
MIN_SEEN = 0.55                       # share of the last 150 ms in which the bat must agree with the fit
LATE_S, MIN_SEEN_LATE = 0.060, 0.87   # ... and of the last 60 ms, when only a bat is this fast: forearms pass the rest
FAST_S = 0.100                        # before this the bat hardly moves and the arms are found instead
MAX_HZ = 260.0                        # more frames than this add nothing but time
MAX_YAW_SDS = 4.0
MAX_APART_S = 0.030                   # contact by the bat and by the body: the body is within 25 ms on 9 of 10 simulated clips
MAX_RMS_M = 0.06
MIN_FPS = 50.0
MARK_SD_PX = 3.0
ENOUGH_MARKS = 6
N_SAMPLES = 40
SD_S = 0.015                          # how far contact may still move from the first fit's in the second


@dataclass
class Seen:
    """Everything the fit needs, in analysis pixels."""
    sample: np.ndarray                # (K,) index into the analysed frames
    obs: BatObs
    ppm: float                        # pixels per metre expected at the hands
    centre: tuple[float, float]
    yaw: float
    yaw_sd: float
    mirrored: bool
    body_t: float = float("nan")      # contact as the body has it
    guess: float = float("nan")       # contact time the final fit started from: the same start gives the same answer

    def covers(self, contact: float) -> bool:
        """Whether the frames around `contact` were searched, or the clip has no more of them."""
        return self.obs.t[0] <= contact - 0.2 and self.obs.t[-1] >= contact + 0.03

    def save(self, path: Path) -> None:
        o = self.obs
        np.savez_compressed(path, sample=self.sample, t=o.t, tip=o.tip, along=o.tip_sd_along, across=o.tip_sd_across, low=o.low,
                            hands=o.hands, hands_sd=o.hands_sd, scalars=[self.ppm, *self.centre, self.yaw, self.yaw_sd, float(self.mirrored), self.body_t, self.guess])

    @classmethod
    def load(cls, path: Path) -> "Seen":
        with np.load(path) as d:
            s = d["scalars"]
            return cls(d["sample"], BatObs(d["t"], d["tip"], d["along"], d["across"], d["low"], d["hands"], d["hands_sd"]), float(s[0]),
                       (float(s[1]), float(s[2])), float(s[3]), float(s[4]), bool(s[5]), float(s[6]), float(s[7]))


@lru_cache(maxsize=2)
def _reference(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def bat_reference() -> dict | None:
    p = REFERENCE_DIR / REFERENCE_FILE
    return _reference(str(p), p.stat().st_mtime) if p.exists() else None


def available() -> bool:
    """Built, and with the numbers this version computes (an older bundle would be compared with other definitions)."""
    ref = bat_reference()
    return (REFERENCE_DIR / PRIOR_FILE).exists() and ref is not None and ref.get("definitions") == definitions()


def heading(prep) -> tuple[float, float, bool]:
    """(camera yaw, expected turn of the bat in the picture, whether the hitter faces the camera). The side a clip was
    filmed from is where the pitcher is in the picture, not which side the hitter bats from."""
    mirrored = prep.bats == "L"
    if prep.camera_view == "side":
        ahead = prep.motion.track_forward
        right = bool(ahead[0] > 0) if ahead is not None else not mirrored
        return (0.0 if right else np.pi), (-1.0 if right else 1.0), right != mirrored
    return (-np.pi / 2 if prep.camera_view == "front" else np.pi / 2), 0.0, False


# --------------------------------------------------------------------------------------------- seeing
def _observe(frames: np.ndarray, t: np.ndarray, hands: np.ndarray, ppm: float, spin: float) -> tuple[BatObs, np.ndarray]:
    bat_px = ppm * DEFAULT_BAT_M
    lag = max(1, int(round(bat_detect.LAG_S / float(np.median(np.diff(t))))))
    fg = np.stack([bat_detect.moving(frames, k, lag) for k in range(len(frames))])
    rough = bat_detect.track(frames, t, hands, bat_px, spin, fg)
    out = [bat_detect.refine(fg[k], rough.grip[k], rough.tip[k], bat_px) for k in range(len(frames))]
    return _as_obs(t, hands, ppm, np.array([o[0] for o in out]), np.array([o[1] for o in out]), np.array([o[2] for o in out])), fg


def _as_obs(t, hands, ppm, grip, tip, sd) -> BatObs:
    ax = tip - grip
    ax = ax / np.maximum(np.linalg.norm(ax, axis=1, keepdims=True), 1e-6)
    sweep = np.linalg.norm(np.gradient(tip, axis=0), axis=1)            # pixels between frames: the blur grows with it
    return BatObs(t, tip, np.hypot(sd, 0.018 * ppm), np.hypot(0.012 * ppm, 0.12 * sweep), tip - 0.33 * ppm * ax, hands,
                  np.full(len(t), 0.06 * ppm))


def _without(obs: BatObs, gone: np.ndarray) -> BatObs:
    """The same observations with the bat unseen in some frames (the hands stay)."""
    hide = lambda a: np.where(gone[:, None], np.nan, a)          # noqa: E731
    return replace(obs, tip=hide(obs.tip), low=hide(obs.low))


def _ball_aside(obs: BatObs, contact: float) -> BatObs:
    near = (obs.t > contact + BALL_S[0]) & (obs.t < contact + BALL_S[1])
    k = np.where(near, 4.0, 1.0)
    return replace(obs, tip_sd_along=obs.tip_sd_along * k, tip_sd_across=obs.tip_sd_across * k)


def _fit(prior: BatPrior, seen: Seen, obs: BatObs, guess: float, sd: float, bat_m: float) -> BatFit | None:
    return fit(prior, obs, guess, seen.yaw, seen.ppm, seen.mirrored, seen.centre, bat_m, sd, seen.yaw_sd)


def look(video: Path, prep, height_m: float | None, height_per_leg: float, contact_t: float, size: tuple[int, int], bat_m: float,
         start_s: float | None, end_s: float | None) -> tuple[Seen, BatFit | None]:
    """Find the bat in the clip. `contact_t` is when the body says contact is."""
    prior = load_bat_prior(REFERENCE_DIR / PRIOR_FILE)
    t = prep.motion.t
    idx = np.flatnonzero((t >= contact_t - BEFORE_S) & (t <= contact_t + AFTER_S))
    thin = int((1.0 / float(np.median(np.diff(t)))) // MAX_HZ) + 1
    idx = idx[::thin]
    wrists = prep.image_smooth[:, [MP["l_wrist"], MP["r_wrist"]]].mean(axis=1)
    hands = np.stack([np.interp(t, t[np.isfinite(c)], c[np.isfinite(c)]) for c in wrists.T], axis=1)
    yaw, spin, facing = heading(prep)
    ppm = prep.quality["leg_length_px"] * height_per_leg / (height_m or DEFAULT_HEIGHT_M) * (HANDS_NEARER if facing else 1.0)

    # only the part of the picture the bat can reach
    reach = 1.5 * ppm * bat_m
    lo = np.maximum(np.floor(hands[idx].min(axis=0) - reach), 0).astype(int)
    hi = np.minimum(np.ceil(hands[idx].max(axis=0) + reach), size).astype(int)
    lookup = {int(prep.frame_index[k]): j for j, k in enumerate(idx)}
    frames = [None] * len(idx)
    for i, _, f in iter_frames(video, max_side=max(size), start_s=start_s, end_s=end_s):
        if i in lookup:
            frames[lookup[i]] = f[lo[1]:hi[1], lo[0]:hi[0]].copy()
        if lookup and i >= max(lookup):
            break
    keep = [j for j, f in enumerate(frames) if f is not None]
    idx, frames = idx[keep], np.stack([frames[j] for j in keep])

    mirrored = prep.bats == "L"
    obs, fg = _observe(frames, t[idx], hands[idx] - lo, ppm, spin)
    obs = replace(obs, tip=obs.tip + lo, low=obs.low + lo, hands=obs.hands + lo)
    # an end on the edge of the picture is where the picture stops, not the bat: only its direction counts
    edge = ((obs.tip < 3) | (obs.tip > np.array(size) - 3)).any(axis=1)
    obs = replace(obs, tip_sd_along=np.where(edge, ppm, obs.tip_sd_along))
    off = np.radians(min(prep.quality.get("camera_off_square_deg") or 0.0, 45.0))
    seen = Seen(idx, obs, float(ppm), (size[0] / 2.0, size[1] / 2.0), yaw, max(np.radians(8.0), off), mirrored, contact_t)

    # the body can be a few frames off on contact; the barrel is fastest there
    speed = np.linalg.norm(np.gradient(obs.tip, obs.t, axis=0), axis=1)
    speed = np.convolve(speed, np.ones(3) / 3, "same")
    guesses = {round(contact_t, 3), round(float(obs.t[int(np.argmax(speed))]), 3)}
    # first the fast part alone: earlier on the arms move more than the bat and are easily taken for it
    fits = [f for g in guesses if (f := _fit(prior, seen, _without(obs, obs.t < g - FAST_S), g, 0.03, bat_m))]
    if not fits:
        return seen, None
    best = min(fits, key=lambda f: f.cost)
    # then every frame, looking again where the swing says the bat must be; what is not there is left out
    p = best.path(obs.t)
    want_tip, want_hand = best.camera.project(p["tip"]), best.camera.project(p["hand"])
    near = 0.10 * ppm
    lost = np.zeros(len(obs.t), dtype=bool)
    tip, low = obs.tip.copy(), obs.low.copy()
    for k in np.flatnonzero(best.inside(obs.t)):
        if np.hypot(*(tip[k] - want_tip[k])) < near:
            continue
        g, e, _ = bat_detect.refine(fg[k], want_hand[k] - lo, want_tip[k] - lo, ppm * bat_m, rounds=2)
        if np.hypot(*(e + lo - want_tip[k])) < near:
            d = (e - g) / max(np.hypot(*(e - g)), 1e-6)
            tip[k], low[k] = e + lo, e + lo - 0.33 * ppm * d
        elif obs.t[k] < best.contact_t - FAST_S:
            lost[k] = True
    seen.obs = _without(replace(obs, tip=tip, low=low), lost)
    seen.guess = best.contact_t
    final = _fit(prior, seen, _ball_aside(seen.obs, best.contact_t), best.contact_t, SD_S, bat_m)
    return seen, final or best


def refit(seen: Seen, contact_t: float | None, bat_m: float, marks: list[dict]) -> BatFit | None:
    """Fit again with a contact the user set (None: found again) and bats they marked: {sample, tip, knob} in analysis pixels."""
    o = seen.obs
    o = replace(o, tip=o.tip.copy(), low=o.low.copy(), tip_sd_along=o.tip_sd_along.copy(), tip_sd_across=o.tip_sd_across.copy())
    apart = int(np.max(np.diff(seen.sample))) if len(seen.sample) > 1 else 1        # above 260 fps not every frame was read
    marks = [m | {"sample": int(seen.sample[np.argmin(np.abs(seen.sample - m["sample"]))])}
             if np.min(np.abs(seen.sample - m["sample"])) < apart else m for m in marks]
    for m in marks:
        k = np.flatnonzero(seen.sample == m["sample"])
        if not k.size:
            raise ValueError(f"frame {m['sample'] + 1} is too far from contact to mark the bat in")
        tip, knob = np.array(m["tip"], float), np.array(m["knob"], float)
        d = tip - knob
        if np.hypot(*d) < 5:
            raise ValueError("the two ends of the bat are on the same spot")
        o.tip[k[0]], o.low[k[0]] = tip, tip - 0.33 * seen.ppm * d / np.hypot(*d)
        o.tip_sd_along[k[0]] = o.tip_sd_across[k[0]] = MARK_SD_PX
    alone = len(marks) >= ENOUGH_MARKS     # then they stand for the whole swing: whatever was found may have been the arms
    if alone:
        o = _without(o, ~np.isin(seen.sample, [m["sample"] for m in marks]))
    start = seen.body_t if alone or not np.isfinite(seen.guess) else seen.guess
    at = contact_t if contact_t is not None else start
    return _fit(load_bat_prior(REFERENCE_DIR / PRIOR_FILE), seen, o if marks else _ball_aside(o, at), at,
                0.002 if contact_t is not None else 0.03 if alone else SD_S, bat_m)


# --------------------------------------------------------------------------------------------- describing
def quality_of(f: BatFit, seen: Seen, marks: list[dict] = ()) -> tuple[float, float, float]:
    """(share of the last 150 ms in which the bat was seen where the fit has it, the same for the last 60 ms, typical miss in
    metres). With enough marks only the marked frames count."""
    t, used = seen.obs.t, f.used
    on = np.isin(seen.sample, [m["sample"] for m in marks]) if len(marks) >= ENOUGH_MARKS else np.ones(len(t), bool)
    share = lambda a, b: float(used[w].mean()) if (w := on & (t > f.contact_t - a) & (t < f.contact_t + b)).any() else 0.0   # noqa: E731
    return share(0.15, 0.03), share(LATE_S, 0.0), f.rms_px / f.camera.scale


def failure(f: BatFit | None, seen: Seen, fps: float, marks: list[dict] = ()) -> str | None:
    if fps < MIN_FPS:
        return f"The clip runs at {fps:.0f} fps; the bat crosses the whole picture between frames. Film at 120-240 fps."
    if f is None:
        return "The bat was not found in the frames around contact."
    step = float(np.median(np.diff(seen.obs.t)))
    if f.contact_t > seen.obs.t[-1] + step:
        return "The clip ends before the bat meets the ball."
    share, late, rms = quality_of(f, seen, marks)
    turned = abs((f.camera.yaw - seen.yaw + np.pi) % (2 * np.pi) - np.pi)
    if rms > MAX_RMS_M or turned > MAX_YAW_SDS * seen.yaw_sd or f.contact_t < seen.obs.t[0] + 0.1:
        return "What moves around the hands does not fit a real swing, so it was probably not the bat."
    if not marks and np.isfinite(seen.body_t) and abs(f.contact_t - seen.body_t) > MAX_APART_S:
        return ("The bat's movement and the body's disagree on when contact was, so what was followed was probably not the bat. If contact is on the "
                "wrong frame, correct it and recompute.")
    if share < MIN_SEEN or late < MIN_SEEN_LATE:
        return (f"The bat could not be followed reliably: in the last {LATE_S * 1000:.0f} ms before contact it was seen where a real swing would "
                f"have it in {100 * late:.0f}% of the frames.")
    return None


def _bucket(fps: float) -> str:
    return min(("240", "120", "60"), key=lambda b: abs(np.log(float(b) / fps)))


def _percentile(table: dict[str, float], v: float) -> float:
    q = sorted((float(k), x) for k, x in table.items())
    tied = [p for p, x in q if abs(x - v) < 1e-9]
    if len(tied) > 1:                       # a cap many reach (100% on plane): the middle of them, not the top
        return (tied[0] + (100.0 if tied[-1] == q[-1][0] else tied[-1])) / 2.0
    return float(np.interp(v, [x for _, x in q], [p for p, _ in q], left=0.0, right=100.0))


def _rating(r: float) -> int:
    return 2 if r >= 0.85 else 1 if r >= 0.70 else 0


def describe(f: BatFit, seen: Seen, fps: float, view: str, bat_m: float, assumed: bool, off_square: bool,
             marks: list[dict] = ()) -> dict:
    """Everything the result page shows about the bat."""
    ref = bat_reference()
    acc = ref["accuracy"]["side" if view == "side" else "behind"][_bucket(fps)]
    # less the average error found in simulation (peak hand speed reads about half a mph low)
    values = {k: v - acc[k]["bias"] for k, v in bat_metrics(f.until_contact()).items()}
    values["on_plane"] = min(values["on_plane"] if values["on_plane"] + acc["on_plane"]["bias"] < 99.9 else 100.0, 100.0)
    spread = [bat_metrics(s.until_contact()) for s in f.samples(N_SAMPLES)]
    share, _, rms = quality_of(f, seen, marks)
    rows = []
    for k in KEYS:
        m, a = BY_KEY[k], acc[k]
        sd = max(float(np.std([s[k] for s in spread])), 1.48 * a["median_error"])
        # only the direction seen from above depends on where the camera stood
        level = _rating(a["r"]) - (1 if (off_square and k == "attack_direction") or share < 0.75 or rms > 0.04 else 0)
        table = ref["distributions"][k]
        rows.append({"key": k, "label": m.label, "unit": m.unit, "decimals": m.decimals, "description": m.description, "value": round(values[k], 3),
                     "sd": round(sd, 3), "percentile": round(_percentile(table, values[k]), 1), "typical": table,
                     "rating": ("low", "medium", "high")[max(level, 0)], "typical_error": a["median_error"]})
    return {
        "available": True, "metrics": rows,
        "bat_length_in": round(bat_m / IN, 1), "bat_length_assumed": assumed,
        "contact_s": f.contact_t, "seen_share": round(share, 3), "misfit_cm": round(100 * rms, 1),
        "camera_distance_m": round(1.0 / f.camera.inv_d, 2), "camera_yaw_deg": round(float(np.degrees(f.camera.yaw)), 1),
        "path": _path3d(f), "series": _series(f, seen),
    }


def _path3d(f: BatFit, hz: float = 250.0) -> dict:
    """The swing for drawing: metres from the hands at contact, +x to the pitcher, +y to the right-handed box, +z up."""
    lo, hi = f.prior.grid[0] / f.tempo, f.prior.grid[-1] / f.tempo
    tau = np.arange(np.ceil(lo * hz) / hz, hi, 1.0 / hz)
    p = f.path(f.contact_t + tau)
    pre = f.until_contact()
    r = lambda a: np.round(a, 3).tolist()                       # noqa: E731
    return {"t_ms": r(tau * 1000), "knob": r(p["knob"]), "hand": r(p["hand"]), "sweet": r(p["sweet"]), "tip": r(p["tip"]),
            "start_ms": round(float(pre["tau"][swing_start(pre)] * 1000), 1)}


def _series(f: BatFit, seen: Seen) -> dict:
    k = f.inside(seen.obs.t)
    p = f.path(seen.obs.t[k])
    v = p["sweet_v"]
    speed = np.linalg.norm(v, axis=1)
    attack = np.degrees(np.arctan2(v[:, 2], np.hypot(v[:, 0], v[:, 1])))
    attack[speed * MPS_TO_MPH < 20.0] = np.nan                   # a direction means little while the barrel is slow
    num = lambda a, d=1: [None if not np.isfinite(x) else round(float(x), d) for x in a]      # noqa: E731
    return {"sample": seen.sample[k].tolist(), "t_ms": num((seen.obs.t[k] - f.contact_t) * 1000), "bat_speed": num(speed * MPS_TO_MPH),
            "hand_speed": num(np.linalg.norm(p["hand_v"], axis=1) * MPS_TO_MPH), "attack_angle": num(attack),
            "bat_angle": num(np.degrees(np.arcsin(np.clip(-p["dir"][:, 2], -1, 1)))), "seen": [bool(x) for x in f.used[k]]}


def image_path(f: BatFit, t: np.ndarray) -> dict[str, np.ndarray]:
    """Where to draw the bat at clip times `t` (analysis pixels, NaN outside the swing)."""
    k = f.inside(t)
    p = f.path(np.where(k, t, f.contact_t))
    out = {n: f.camera.project(p[n]) for n in ("knob", "tip", "sweet")}
    for v in out.values():
        v[~k] = np.nan
    pre = f.until_contact()
    out["start_t"] = f.contact_t + float(pre["tau"][swing_start(pre)])
    return out


def quiet(fn, *a, **kw):
    """Small matrices: BLAS threads only get in each other's way."""
    with threadpool_limits(1):
        return fn(*a, **kw)


__all__ = ["METRICS", "Seen", "available", "describe", "failure", "image_path", "look", "quiet", "refit"]
