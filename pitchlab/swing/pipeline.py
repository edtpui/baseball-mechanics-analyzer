"""End-to-end analysis of one uploaded clip, and re-computation with manually corrected events."""
from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from . import __version__
from ..pipeline import AnalysisError as _AppAnalysisError
from . import bat_track
from .bat import DEFAULT_BAT_M, IN
from .. import tracking
from ..motion_prior import load_prior
from .coaching import findings, rules_report
from .config import ANALYSIS_MAX_SIDE, MAX_FRAMES, REFERENCE_DIR, RENDER_MAX_SIDE
from .events import EVENT_NAMES, Events, calib_for_view, detect_events, swing_hand_speed, validate_order
from .kinematics import kinematics
from .metrics import METRIC_BY_KEY, METRIC_KEYS, MPS_TO_MPH, PEAK_WINDOW_S, compute_metrics, hands_untracked
from .model import predict
from ..pose import MODEL_VARIANTS, PoseTrack, estimate
from .preprocess import OFF_SQUARE_WARN_DEG, Prepared, PreprocessError, prepare
from .reference import Reference, bat_speed_band, fps_bucket, get_reference, view_bucket
from .render import render_keyframes, render_overlay
from .skeleton import MP, mediapipe_indices
from ..storage import _finite, read_json, write_json  # noqa: F401
from ..video_io import VideoError, iter_frames, open_readable

log = logging.getLogger(__name__)

LEVELS = ("high_school", "college", "independent", "milb", "pro", "youth", "other")
REFERENCE_LEVELS = ("high_school", "college", "independent", "milb")
SERIES_KEYS = ("pelvis_rot_velo", "torso_rot_velo", "lead_arm_speed", "hand_speed", "hip_shoulder_sep", "pelvis_rot",
               "torso_rot", "lead_knee_flexion", "trunk_flexion", "trunk_lateral", "rear_elbow_flexion",
               "lead_elbow_flexion", "rear_shoulder_abduction", "foot_speed")
MAX_SERIES_POINTS = 600
MIN_FPS_TO_PREDICT = 45.0


class AnalysisError(_AppAnalysisError):
    """A user-facing failure (bad video, no hitter found...). The app's job queue reports these as failures
    of the clip, not crashes."""


@dataclass
class Options:
    bats: str = "auto"                   # auto | R | L
    alignment: str = "square"            # square | angled
    capture_fps: float | None = None     # real capture rate of slow-motion exports
    model: str = "full"                  # lite | full | heavy
    trim_start_s: float | None = None
    trim_end_s: float | None = None
    height_cm: float | None = None
    weight_kg: float | None = None
    bat_speed_mph: float | None = None   # bat-sensor reading, optional (picks the comparison band)
    bat_length_in: float | None = None   # sets the scale of the bat's path; 33 in when not given
    level: str | None = None
    label: str = ""

    def validate(self) -> "Options":
        if self.bats not in ("auto", "R", "L"):
            raise ValueError("batting side must be auto, R or L")
        if self.alignment not in ("square", "angled"):
            raise ValueError("camera alignment must be square or angled")
        if self.model not in MODEL_VARIANTS:
            raise ValueError(f"model must be one of {', '.join(MODEL_VARIANTS)}")
        checks = {"capture_fps": (15, 2000), "trim_start_s": (0, 36000), "trim_end_s": (0, 36000),
                  "height_cm": (120, 230), "weight_kg": (30, 200), "bat_speed_mph": (30, 110),
                  "bat_length_in": (24, 36)}
        for name, (lo, hi) in checks.items():
            v = getattr(self, name)
            if v is not None and not (lo <= v <= hi):
                raise ValueError(f"{name} must be between {lo} and {hi}")
        if self.trim_start_s is not None and self.trim_end_s is not None and self.trim_end_s <= self.trim_start_s:
            raise ValueError("trim end must be after trim start")
        if self.level is not None and self.level not in LEVELS:
            raise ValueError(f"level must be one of {', '.join(LEVELS)}")
        self.label = (self.label or "")[:120]
        return self

    @classmethod
    def from_dict(cls, d: dict) -> "Options":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known}).validate()

    @property
    def bat_m(self) -> float:
        return self.bat_length_in * IN if self.bat_length_in else DEFAULT_BAT_M

    @property
    def height_m(self) -> float | None:
        return self.height_cm / 100.0 if self.height_cm else None


def _poorly_seen(prep: Prepared, ev: Events) -> frozenset[str]:
    """Body metrics whose hips or shoulders were mostly reconstructed at the moment they are read: shown, but
    rated one level lower."""
    if prep.measured3 is None:
        return frozenset()
    t = prep.motion.t
    hips, shoulders = [MP["l_hip"], MP["r_hip"]], [MP["l_shoulder"], MP["r_shoulder"]]
    out = set()
    for key in METRIC_KEYS:
        joints = (hips if "pelvis" in key else []) + (shoulders if "torso" in key else [])
        if "hip_shoulder" in key or "trunk" in key:
            joints = hips + shoulders
        name = key.rsplit("_", 1)[-1]
        at = getattr(ev, name) if name in EVENT_NAMES else None
        sel = np.abs(t - t[at]) <= 0.02 if at is not None else (t >= t[ev.fp] - 0.1) & (t <= t[ev.contact] + 0.02)
        if joints and sel.any() and prep.measured3[np.ix_(sel, joints)].all(axis=1).mean() < 0.6:
            out.add(key)
    return frozenset(out)


# ------------------------------------------------------------------------------------------ assembly
def _unavailable_reasons(prep: Prepared, ev: Events, has_height: bool, withheld: dict[str, str]) -> dict[str, str]:
    """Why a metric has no value; `withheld` are the reasons known from computing it."""
    out = {}
    for k in METRIC_KEYS:
        md = METRIC_BY_KEY[k]
        if k in withheld:
            out[k] = withheld[k]
        elif md.needs_heading and not prep.heading_known:
            out[k] = "Needs a camera squared to the pitcher-plate line."
        elif md.needs_translation and prep.motion.track_forward is None:
            out[k] = "Needs a static side-on camera."
        elif md.needs_height and not has_height:
            out[k] = "Enter the hitter's height to convert this to mph."
        elif md.needs_load and ev.load is None:
            out[k] = "The load (maximum hip coil) is not in the clip."
        elif hands_untracked(prep.motion, ev, k):
            out[k] = "The hands were blurred or untracked at this moment; film at 120-240 fps."
        else:
            out[k] = "Landmarks were missing at the event."
    return out


def _series(prep: Prepared, kin: dict, ev: Events, hand_mph_per_ll: float | None) -> dict:
    t = prep.motion.t
    first = next((k for k in (ev.lift, ev.load) if k is not None), None)
    start_t = t[first] - 0.25 if first is not None else t[ev.fp] - 0.6
    lo = int(np.searchsorted(t, start_t))
    hi = int(np.searchsorted(t, t[ev.contact] + 0.3))
    lo, hi = max(0, lo), min(len(t), max(hi, lo + 2))
    idx = np.arange(lo, hi)
    if idx.size > MAX_SERIES_POINTS:
        idx = np.unique(np.linspace(lo, hi - 1, MAX_SERIES_POINTS).round().astype(int))
    data = {"sample": idx.tolist(), "t_ms": ((t[idx] - t[ev.contact]) * 1000.0).round(2).tolist()}
    for k in SERIES_KEYS:
        data[k] = [None if not np.isfinite(x) else round(float(x), 2) for x in kin[k][idx]]
    # False where the hands or elbows were not seen and their path was reconstructed or bridged
    data["hands_measured"] = [bool(x) for x in kin["hands_valid"][idx]]
    if hand_mph_per_ll:
        data["hand_speed_mph"] = [None if v is None else round(v * hand_mph_per_ll, 2) for v in data["hand_speed"]]
    return data


def _quality_warnings(prep: Prepared, ev: Events, ref: Reference) -> list[str]:
    q = prep.quality
    w = list(prep.notes) + list(ev.notes)
    t = prep.motion.t
    fps = q["fps_effective"]
    if fps < 100:
        w.append(f"The clip runs at {fps:.0f} fps. Hand and arm speeds and contact timing need 120-240 fps; their "
                 "ratings were lowered accordingly.")
    cal = ref.calibration
    dur = t[ev.contact] - t[ev.fp]
    hi = cal.get("fp_to_contact_p95_s", 0.153)
    lo = cal.get("fp_to_contact_p05_s", 0.058)
    if dur > 3 * hi:
        w.append(f"Foot plant to contact took {dur * 1000:.0f} ms (typical {lo * 1000:.0f}-{hi * 1000:.0f} ms). "
                 "If this is a slow-motion clip, re-run it with the capture frame rate (e.g. 240).")
    elif dur < 0.5 * lo:
        w.append(f"Foot plant to contact took only {dur * 1000:.0f} ms; check the capture frame rate setting.")
    if q["pose_detected_fraction_window"] < 0.9:
        w.append(f"The pose model lost the hitter in {100 * (1 - q['pose_detected_fraction_window']):.0f}% of "
                 "frames around the swing; gaps were interpolated.")
    if q["key_joint_visibility_window"] < 0.5:
        w.append("The hands or the front foot are hard to see during the swing (low landmark visibility); film "
                 "from the open side (facing the hitter's chest) and avoid netting or people in front of the hitter.")
    swaps = sum(q["swaps_repaired"].values())
    if swaps > 0.1 * q["frames"]:
        w.append(f"The pose model confused left and right in {swaps} frames (repaired automatically).")
    return w


# A real swing's peak hand speed, relative to the Driveline median for the same view and frame rate. Below FAIL
# the clip is slow motion played at its playback rate (every time and speed is wrong) or holds no swing.
# Simulated: played at half speed 0.45-0.76 (median 0.56), at a quarter 0.25-0.45; the slowest real swing in the
# Driveline data 0.65. The hips' rotation speed separates them as well (slowest real swing 0.62).
SWING_SPEED_FAIL = 0.5
SWING_SPEED_WARN = 0.65


def swing_check(prep: Prepared, kin: dict, ev: Events, ref: Reference) -> dict:
    t, ct, fps = prep.motion.t, prep.motion.t[ev.contact], prep.quality["fps_effective"]
    if not ev.contact_in_clip:          # the fastest part may be missing
        return {"signal": None, "peak": None, "typical": None, "ratio": None, "fail": False, "warn": False}
    # off square the image foreshortens the hands' path, so they are judged in 3D like a view from behind
    square = (prep.quality.get("camera_off_square_deg") or 0.0) <= OFF_SQUARE_WARN_DEG
    view = view_bucket(prep.camera_view) if square else "behind"
    if np.mean(kin["hands_valid"][(t >= ct - 0.15) & (t <= ct + 0.05)]) >= 0.8:
        signal = "hands"
        peak = swing_hand_speed(t, kin, ev.contact, view)
        typical = (ref.calibration.get("swing_hand_speed") or {}).get(view, {}).get(fps_bucket(fps))
    else:                               # the hands were not seen at their fastest: judge the hips
        signal = "hips"
        turn = np.abs(kin["pelvis_rot_velo"][(t >= ct - PEAK_WINDOW_S[0]) & (t <= ct + PEAK_WINDOW_S[1])])
        peak = float(np.nanmax(turn)) if np.isfinite(turn).any() else float("nan")
        dist = ref.condition(fps, view)["distributions"].get("max_pelvis_rot_velo")
        typical = dist["percentiles"]["50"] if dist else None
    ratio = peak / typical if typical and np.isfinite(peak) else None
    return {"signal": signal, "peak": peak, "typical": typical, "ratio": ratio,
            "fail": ratio is not None and ratio < SWING_SPEED_FAIL,
            "warn": ratio is not None and ratio < SWING_SPEED_WARN}


def _swing_speeds(chk: dict) -> str:
    unit, d = ("leg lengths/s", 1) if chk["signal"] == "hands" else ("degrees/s", 0)
    return f"{chk['peak']:.{d}f} vs a typical {chk['typical']:.0f} {unit}"


def swing_failure_message(chk: dict) -> str:
    return (f"Couldn't find a full-speed swing in this clip: the {chk['signal']} move far slower than any hitter's in the "
            f"Driveline data ({_swing_speeds(chk)}). Either the clip does not include the swing, or it is a slow-motion "
            "video that plays slowed down - then upload it again with Capture frame rate set to the rate it was "
            "filmed at (usually 120 or 240).")


def _drop_implausible(raw: dict, fps: float, view: str, ref: Reference, withheld: dict[str, str]) -> None:
    """Withhold values no swing in the reference comes near: they are tracking failures, and would otherwise
    lead the coaching report and feed the bat-speed model."""
    for k, v in raw.items():
        if v is not None and ref.implausible(k, v, fps, view):
            md = METRIC_BY_KEY[k]
            withheld[k] = (f"Measured {v:.{md.decimals}f} {md.unit}, far outside anything in the reference group, so the "
                           "tracking must have failed here.")
            raw[k] = None


def assemble(prep: Prepared, ev: Events, ref: Reference, opts: Options, video: dict, bat: dict | None = None) -> dict:
    kin = kinematics(prep.motion)
    withheld: dict[str, str] = {}
    raw = compute_metrics(prep.motion, kin, ev, ref.height_per_leg_length, opts.height_m, ref.height_per_leg_length_3d,
                          withheld)
    t = prep.motion.t
    fps = prep.quality["fps_effective"]
    view = prep.camera_view
    _drop_implausible(raw, fps, view, ref, withheld)
    measured_heading = bool(prep.quality.get("heading_measured"))
    if measured_heading:
        raw["stride_angle"] = None
        withheld["stride_angle"] = "The camera is off square and its angle was measured partly from the stride itself."

    body = None
    if opts.height_cm and opts.weight_kg:
        body = {"height_m": opts.height_cm / 100.0, "mass_kg": opts.weight_kg}
    # the models are trained on 60-240 fps clips; peak speeds read lower at 30 fps
    predictions = predict(ref.models, raw, body) if ref.models and fps >= MIN_FPS_TO_PREDICT else []

    band_source = None
    speed_for_band = None
    if opts.bat_speed_mph:
        speed_for_band, band_source = opts.bat_speed_mph, "sensor"
    elif bat and bat["available"]:
        speed_for_band, band_source = next(m["value"] for m in bat["metrics"] if m["key"] == "bat_speed"), "measured"
    else:
        bp = next((p for p in predictions if p["target"] == "bat_speed_mph" and p["reportable"]), None)
        if bp:
            speed_for_band, band_source = bp["value"], "predicted"
    level = opts.level if opts.level in REFERENCE_LEVELS else None
    lower = frozenset(k for k in METRIC_KEYS if METRIC_BY_KEY[k].needs_heading and measured_heading) | _poorly_seen(prep, ev)
    metrics = ref.compare(raw, fps, unavailable=_unavailable_reasons(prep, ev, opts.height_m is not None, withheld),
                          bat_speed_mph=speed_for_band, level=level, view=view, lower=lower)

    warnings = _quality_warnings(prep, ev, ref)
    chk = swing_check(prep, kin, ev, ref)
    if chk["warn"]:
        warnings.append(f"The {chk['signal']} move slower than any hitter's in the Driveline reference "
                        f"({_swing_speeds(chk)}). If this is a slow-motion clip that plays slowed down, re-run it with the "
                        "capture frame rate; otherwise read the results with caution.")
    pelvis_ct = kin["pelvis_rot"][ev.contact]
    if np.isfinite(pelvis_ct) and prep.heading_known and not (20.0 <= pelvis_ct <= 200.0):
        warnings.append("At contact the hips do not face the pitcher in the reconstructed 3D pose; rotation metrics "
                        "may be invalid (check the batting-side setting).")

    events = {}
    for name, k in ev.as_dict().items():
        events[name] = None if k is None else {
            "sample": int(k), "frame": int(prep.frame_index[k]), "t_s": float(t[k]),
            "ms_from_contact": float((t[k] - t[ev.contact]) * 1000.0), "source": ev.source.get(name, "auto")}

    hand_mph_per_ll = (opts.height_m / ref.height_per_leg_length_3d * MPS_TO_MPH) if opts.height_m else None
    src = ref.bundle.get("source", {})
    result = {
        "analysis_version": __version__,
        "computed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "athlete": {"bats": prep.bats, "bats_detected_in_video": prep.bats_detected,
                    "height_cm": opts.height_cm, "weight_kg": opts.weight_kg, "level": opts.level,
                    "sensor_bat_speed_mph": opts.bat_speed_mph},
        "reference_group": {"n_swings": src.get("n_swings"), "n_hitters": src.get("n_athletes")},
        "video": video | {"fps_effective": fps, "samples": int(len(t)), "capture_fps_override": opts.capture_fps},
        "quality": prep.quality | {"warnings": warnings, "heading_known": prep.heading_known, "swing_check": chk},
        "events": events,
        "event_summary": {k: round(v["ms_from_contact"]) for k, v in events.items() if v and k != "contact"},
        "metrics": metrics,
        "comparison_band": None if speed_for_band is None else {
            "bat_speed_mph": speed_for_band, "source": band_source, "band": bat_speed_band(speed_for_band)},
        "predictions": predictions,
        "bat": bat,
        "series": _series(prep, kin, ev, hand_mph_per_ll),
        # ms from contact for every analysed sample: exact on variable-frame-rate clips, where
        # "sample / fps" is not
        "timeline_ms": [round(float(x), 1) for x in (t - t[ev.contact]) * 1000.0],
    }
    result["findings"] = findings(metrics)
    result["report"] = {"source": "rules", "text": rules_report(result)}
    return result


# ------------------------------------------------------------------------------------------ the bat
def _bat_result(fit, seen, prep: Prepared, opts: Options, marks: list[dict]) -> dict:
    fps = prep.quality["fps_effective"]
    why = bat_track.failure(fit, seen, fps, marks)
    if why:
        # below the frame-rate limit marks cannot help either, so the page is not told where they could go
        where = {"markable": [int(seen.sample[0]), int(seen.sample[-1])]} if fps >= bat_track.MIN_FPS else {}
        return {"available": False, "reason": why, "marks": marks} | where
    off = (prep.quality.get("camera_off_square_deg") or 0.0) > OFF_SQUARE_WARN_DEG or not prep.heading_known
    return bat_track.quiet(bat_track.describe, fit, seen, fps, prep.camera_view, opts.bat_m, opts.bat_length_in is None, off, marks) \
        | {"marks": marks, "markable": [int(seen.sample[0]), int(seen.sample[-1])]}


def _find_bat(readable: Path, analysis_dir: Path, prep: Prepared, ev: Events, ref: Reference, opts: Options, size: tuple[int, int]):
    """(the fit or None, where to draw it, its description). A clip without a trackable bat still gets its body analysis."""
    (analysis_dir / "bat.npz").unlink(missing_ok=True)           # an earlier run's, with other settings
    if not bat_track.available():
        return None, None, {"available": False, "reason": "The bat model is not built (scripts/bat_build_reference.py).", "marks": []}
    try:
        seen, fit = bat_track.quiet(bat_track.look, readable, prep, opts.height_m, ref.height_per_leg_length, prep.motion.t[ev.contact],
                                    size, opts.bat_m, opts.trim_start_s, opts.trim_end_s)
        seen.save(analysis_dir / "bat.npz")
        out = _bat_result(fit, seen, prep, opts, [])
        if not out["available"]:
            return None, None, out
        return fit, bat_track.image_path(fit, prep.motion.t), out
    except Exception:  # noqa: BLE001 - the bat must never cost the user the rest of the analysis
        log.exception("bat tracking failed")
        return None, None, {"available": False, "reason": "Looking for the bat failed on this clip.", "marks": []}


def _contact_from_bat(prep: Prepared, kin: dict, ev: Events, ref: Reference, fit, fixed: dict[str, int] | None = None) -> Events:
    """The barrel gives contact to a millisecond or two, the body to several: take it from the bat."""
    t = prep.motion.t
    if fit is None or not t[0] < fit.contact_t < t[-1]:
        return ev
    k = int(np.argmin(np.abs(t - fit.contact_t)))
    out = detect_events(t, kin, calib_for_view(ref.calibration, prep.camera_view), (fixed or {}) | {"contact": k})
    out.source["contact"] = "bat"
    return out


# ------------------------------------------------------------------------------------------ running
def _second_opinions(readable: Path, track: PoseTrack, opts: Options, info, ref: Reference, progress) -> tuple[list[PoseTrack], float | None]:
    """Extra pose passes over a badly tracked swing (tracking.py). The strongest pose model is used whatever the
    first pass ran with: the stretch is short and this is where the weaker ones fail."""
    prior = load_prior(REFERENCE_DIR / tracking.PRIOR_FILE)
    if prior is None:
        return [], None
    t = np.arange(len(track.t)) / float(opts.capture_fps) if opts.capture_fps else track.t - track.t[0]
    progress(0.70, "Checking the tracking")
    # with the side unknown, whichever explains the motion better says when it happens
    sides = ("R", "L") if opts.bats == "auto" else (opts.bats,)
    event_t, _ = min((tracking.locate_event(prior, t, track, mediapipe_indices(s), mediapipe_indices("L" if s == "R" else "R"),
                                            s == "L") for s in sides), key=lambda found: found[1])
    try:
        extra = tracking.extra_passes(readable, track, event_t, "heavy", ANALYSIS_MAX_SIDE, opts.trim_start_s,
                                     opts.trim_end_s, t, lambda f: progress(0.70 + 0.02 * f, "Re-tracking the fast part"))
        return extra, event_t
    except (FileNotFoundError, VideoError, ValueError) as exc:
        log.warning("extra pose passes skipped: %s", exc)
        return [], event_t


def run(analysis_dir: Path, opts: Options, input_path: Path,
        progress: Callable[[float, str], None] = lambda f, s: None) -> dict:
    ref = get_reference()
    started = time.time()
    progress(0.01, "Reading video")
    try:
        readable, info = open_readable(input_path, analysis_dir)
    except VideoError as exc:
        raise AnalysisError(f"Could not read the video: {exc}") from exc

    est_frames = info.frame_count
    if opts.trim_start_s is not None or opts.trim_end_s is not None:
        a = opts.trim_start_s or 0.0
        b = opts.trim_end_s or info.duration_s
        est_frames = int(max(0.0, b - a) * info.fps) if info.duration_s else info.frame_count
    if est_frames > MAX_FRAMES:
        raise AnalysisError(f"The selected range has about {est_frames} frames (limit {MAX_FRAMES}). Trim the "
                            "clip to the swing with the start/end fields.")

    progress(0.03, "Estimating pose")
    total = max(est_frames, 1)

    def pose_progress(k: int) -> None:
        if k % 15 == 0:
            progress(0.03 + 0.67 * min(k / total, 1.0), f"Estimating pose ({k}/{total} frames)")

    frames = iter_frames(readable, max_side=ANALYSIS_MAX_SIDE, start_s=opts.trim_start_s, end_s=opts.trim_end_s)
    try:
        track = estimate(frames, opts.model, expected_frames=total, progress=pose_progress)
    except ValueError as exc:
        raise AnalysisError(str(exc)) from exc
    if len(track.t) > MAX_FRAMES:
        raise AnalysisError(f"The clip has {len(track.t)} frames (limit {MAX_FRAMES}); trim it to the swing.")
    track.extra, contact_t = _second_opinions(readable, track, opts, info, ref, progress)
    track.save(analysis_dir / "pose.npz")

    progress(0.72, "Detecting events and computing metrics")
    try:
        prep = prepare(track, opts.bats, opts.alignment, opts.capture_fps, ref.calibration, contact_t)
        kin = kinematics(prep.motion)
        ev = detect_events(prep.motion.t, kin, calib_for_view(ref.calibration, prep.camera_view))
    except PreprocessError as exc:
        raise AnalysisError(str(exc)) from exc
    except ValueError as exc:
        raise AnalysisError(f"Could not analyse the motion: {exc}") from exc

    video = info.as_dict() | {"decoded_path": readable.name, "analysis_size": [track.width, track.height]}
    progress(0.74, "Following the bat")
    bat_fit, drawn, bat = _find_bat(readable, analysis_dir, prep, ev, ref, opts, (track.width, track.height))
    ev = _contact_from_bat(prep, kin, ev, ref, bat_fit)
    result = assemble(prep, ev, ref, opts, video, bat)
    if result["quality"]["swing_check"]["fail"]:
        raise AnalysisError(swing_failure_message(result["quality"]["swing_check"]))

    progress(0.8, "Rendering key frames")
    result["keyframes"] = render_keyframes(readable, analysis_dir / "keyframes", prep.frame_index, prep.image_smooth,
                                           (track.width, track.height), prep.bats, ev.as_dict(), RENDER_MAX_SIDE,
                                           opts.trim_start_s, opts.trim_end_s, prep.measured, drawn, prep.motion.t)
    progress(0.83, "Rendering overlay video")
    size = render_overlay(readable, analysis_dir / "overlay.mp4", prep.frame_index, prep.image_smooth,
                          (track.width, track.height), prep.bats, info.fps, RENDER_MAX_SIDE,
                          opts.trim_start_s, opts.trim_end_s,
                          progress=lambda f: progress(0.83 + 0.16 * f, "Rendering overlay video"),
                          measured=prep.measured, bat=drawn, t=prep.motion.t)
    result["overlay"] = {"file": "overlay.mp4", "fps": info.fps, "size": list(size), "frames": int(len(prep.motion.t))}
    result["processing_s"] = round(time.time() - started, 1)
    write_json(analysis_dir / "result.json", result)
    progress(1.0, "Done")
    return result


def recompute_with_events(analysis_dir: Path, opts: Options, input_path: Path, manual: dict[str, int | None],
                          marks: list[dict] | None = None) -> dict:
    """Re-derive every metric with user-corrected event samples (no new pose estimation). Events the user set,
    now or in an earlier correction, stay where they are; the others are found again around them, and the notes
    about them are written afresh. `marks` are bats the user marked ({sample, tip, knob}, analysis pixels); None keeps
    the earlier ones."""
    ref = get_reference()
    prev = read_json(analysis_dir / "result.json")
    track = PoseTrack.load(analysis_dir / "pose.npz")
    prep = prepare(track, opts.bats, opts.alignment, opts.capture_fps, ref.calibration,
                   prev["quality"].get("tracking", {}).get("event_s"))
    n = len(prep.motion.t)
    fixed: dict[str, int] = {}
    for k in EVENT_NAMES:
        before = prev["events"].get(k)
        new = manual.get(k)
        if new is not None and (before is None or new != before["sample"]):
            fixed[k] = int(new)
        elif before is not None and before["source"] == "manual":
            fixed[k] = int(before["sample"])
    for k, v in fixed.items():
        if not 0 <= v < n:
            raise ValueError(f"{k} frame {v} is outside 0..{n - 1}")
    kin = kinematics(prep.motion)
    ev = detect_events(prep.motion.t, kin, calib_for_view(ref.calibration, prep.camera_view), fixed)
    bat, bat_fit, redraw = prev.get("bat"), None, False
    if (analysis_dir / "bat.npz").exists() and bat_track.available():
        seen = bat_track.Seen.load(analysis_dir / "bat.npz")
        old = (bat or {}).get("marks") or []
        redraw = marks is not None or (fixed.get("contact") is not None and fixed["contact"] != prev["events"]["contact"]["sample"])
        marks = old if marks is None else marks
        given = prep.motion.t[fixed["contact"]] if "contact" in fixed else None
        if given is not None and not seen.covers(given):        # contact was far off: look where it really is
            video = analysis_dir / prev["video"]["decoded_path"]
            seen, _ = bat_track.quiet(bat_track.look, video if video.exists() else input_path, prep, opts.height_m,
                                      ref.height_per_leg_length, given, (track.width, track.height), opts.bat_m,
                                      opts.trim_start_s, opts.trim_end_s)
            marks = [m for m in (old if marks is None else marks) if m["sample"] in seen.sample]
            seen.save(analysis_dir / "bat.npz")
        if given is not None:
            seen.body_t = float(given)                         # the user's contact overrules the body's
        found = bat_track.quiet(bat_track.refit, seen, given, opts.bat_m, marks)
        bat = _bat_result(found, seen, prep, opts, marks)
        bat_fit = found if bat["available"] else None
        if "contact" not in fixed:
            ev = _contact_from_bat(prep, kin, ev, ref, bat_fit, fixed)
    elif marks:
        raise ValueError("Re-run this clip first: it was analysed before the app could follow the bat.")
    drawn = None if bat_fit is None else bat_track.image_path(bat_fit, prep.motion.t)
    validate_order(ev, n)
    readable = analysis_dir / prev["video"]["decoded_path"]
    if not readable.exists():
        readable = input_path
    result = assemble(prep, ev, ref, opts, prev["video"], bat)
    result["keyframes"] = render_keyframes(readable, analysis_dir / "keyframes", prep.frame_index, prep.image_smooth,
                                           (track.width, track.height), prep.bats, ev.as_dict(), RENDER_MAX_SIDE,
                                           opts.trim_start_s, opts.trim_end_s, prep.measured, drawn, prep.motion.t)
    for k in ("overlay", "processing_s"):
        if k in prev:
            result[k] = prev[k]
    if (prev.get("analysis_version") != __version__ or redraw) and "overlay" in prev:
        # the skeleton in the old overlay came from the older tracking, or the bat moved
        fps = prev["overlay"]["fps"]
        size = render_overlay(readable, analysis_dir / "overlay.mp4", prep.frame_index, prep.image_smooth,
                              (track.width, track.height), prep.bats, fps, RENDER_MAX_SIDE, opts.trim_start_s,
                              opts.trim_end_s, measured=prep.measured, bat=drawn, t=prep.motion.t)
        result["overlay"] = {"file": "overlay.mp4", "fps": fps, "size": list(size), "frames": n}
    if prev.get("llm_report"):
        result["llm_report"] = prev["llm_report"] | {"stale": True}
    write_json(analysis_dir / "result.json", result)
    return result


def options_dict(opts: Options) -> dict:
    return asdict(opts)
