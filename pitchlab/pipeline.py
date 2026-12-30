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
from .coaching import findings, rules_report
from . import tracking
from .config import ANALYSIS_MAX_SIDE, MAX_FRAMES, REFERENCE_DIR, RENDER_MAX_SIDE
from .events import Events, calib_for_view, detect_events, release_hand_speed, validate_order
from .kinematics import kinematics
from .metrics import (AT_RELEASE, METRIC_BY_KEY, METRIC_KEYS, arm_untracked, compute_metrics, normalise_er, normalise_rotation,
                      poorly_seen)
from .model import predict
from .motion_prior import load_prior
from .pose import MODEL_VARIANTS, PoseTrack, estimate
from .preprocess import Prepared, PreprocessError, prepare
from .reference import Reference, fps_bucket, get_reference, velocity_band
from .render import render_keyframes, render_overlay
from .skeleton import J, mediapipe_indices
from .storage import read_json, write_json
from .video_io import VideoError, iter_frames, open_readable

log = logging.getLogger(__name__)

LEVELS = ("high_school", "college", "independent", "milb", "pro", "youth", "other")
SERIES_KEYS = ("pelvis_rot_velo", "torso_rot_velo", "elbow_ext_velo", "hip_shoulder_sep", "pelvis_rot",
               "torso_rot", "lead_knee_flexion", "trunk_flexion", "trunk_lateral", "shoulder_er",
               "shoulder_abduction", "elbow_flexion", "wrist_speed", "foot_speed")
MAX_SERIES_POINTS = 600
MIN_FPS_TO_PREDICT = 45.0


class AnalysisError(RuntimeError):
    """A user-facing failure (bad video, no pitcher found...)."""


@dataclass
class Options:
    throws: str = "auto"                 # auto | R | L
    alignment: str = "square"            # square | angled
    capture_fps: float | None = None     # real capture rate of slow-motion exports
    model: str = "full"                  # lite | full | heavy
    trim_start_s: float | None = None
    trim_end_s: float | None = None
    height_cm: float | None = None
    weight_kg: float | None = None
    velocity_mph: float | None = None    # radar gun reading, optional
    level: str | None = None
    label: str = ""

    def validate(self) -> "Options":
        if self.throws not in ("auto", "R", "L"):
            raise ValueError("throws must be auto, R or L")
        if self.alignment not in ("square", "angled"):
            raise ValueError("camera alignment must be square or angled")
        if self.model not in MODEL_VARIANTS:
            raise ValueError(f"model must be one of {', '.join(MODEL_VARIANTS)}")
        checks = {"capture_fps": (15, 2000), "trim_start_s": (0, 36000), "trim_end_s": (0, 36000),
                  "height_cm": (120, 230), "weight_kg": (30, 200), "velocity_mph": (30, 110)}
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


# ------------------------------------------------------------------------------------------ assembly
def _unavailable_reasons(prep: Prepared, ev: Events, implausible: set[str] = frozenset()) -> dict[str, str]:
    out = {}
    for k in METRIC_KEYS:
        md = METRIC_BY_KEY[k]
        if k in implausible:
            out[k] = "The tracking gave a value no pitcher produces, so it is not shown."
        elif k in AT_RELEASE and not ev.release_in_clip:
            out[k] = "The clip ends before release."
        elif md.needs_heading and not prep.heading_known:
            out[k] = "Needs a camera squared to the mound-home line."
        elif md.needs_translation and prep.motion.track_forward is None:
            out[k] = "Needs a static side-on camera."
        elif arm_untracked(prep.motion, ev, k):
            out[k] = "The throwing arm was blurred or untracked at this moment; film at 120-240 fps."
        elif k in ("max_shoulder_er", "elbow_flexion_mer") and ev.source.get("mer") == "estimated":
            out[k] = "Max layback itself was not seen, only placed at its typical time."
        elif k == "stride_length" and ev.pkh is None:
            out[k] = "Peak knee height is not in the clip."
        else:
            out[k] = "Landmarks were missing at the event."
    return out


def _series(prep: Prepared, kin: dict, ev: Events) -> dict:
    t = prep.motion.t
    start_t = t[ev.pkh] - 0.25 if ev.pkh is not None else t[ev.fp] - 0.6
    lo = int(np.searchsorted(t, start_t))
    hi = int(np.searchsorted(t, t[ev.br] + 0.3))
    lo, hi = max(0, lo), min(len(t), max(hi, lo + 2))
    idx = np.arange(lo, hi)
    if idx.size > MAX_SERIES_POINTS:
        idx = np.unique(np.linspace(lo, hi - 1, MAX_SERIES_POINTS).round().astype(int))
    er = kin["shoulder_er"]
    data = {"sample": idx.tolist(), "t_ms": ((t[idx] - t[ev.br]) * 1000.0).round(2).tolist()}
    for k in SERIES_KEYS:
        v = normalise_er(er, ev.fp) if k == "shoulder_er" else \
            normalise_rotation(kin[k], ev.fp) if k in ("pelvis_rot", "torso_rot") else kin[k]
        data[k] = [None if not np.isfinite(x) else round(float(x), 2) for x in v[idx]]
    if prep.motion.measured is not None:                                 # the same for the hip and shoulder lines
        for name, joints in (("hips_measured", ("r_hip", "l_hip")), ("shoulders_measured", ("t_shoulder", "g_shoulder"))):
            data[name] = [bool(x) for x in prep.motion.measured[idx][:, [J[j] for j in joints]].all(axis=1)]
    data["arm_measured"] = [bool(x) for x in kin["arm_valid"][idx]]      # False: bridged or reconstructed
    return data


def _quality_warnings(prep: Prepared, ev: Events, ref: Reference) -> list[str]:
    q = prep.quality
    w = list(prep.notes) + list(ev.notes)
    t = prep.motion.t
    fps = q["fps_effective"]
    if fps < 100:
        w.append(f"The clip runs at {fps:.0f} fps. Release-phase arm metrics need 120-240 fps; their ratings "
                 "were lowered accordingly.")
    cal = ref.calibration
    dur = t[ev.br] - t[ev.fp]
    hi = cal.get("fp_to_br_p95_s", 0.162)
    lo = cal.get("fp_to_br_p05_s", 0.108)
    if dur > 3 * hi:
        w.append(f"Foot plant to release took {dur * 1000:.0f} ms (typical {lo * 1000:.0f}-{hi * 1000:.0f} ms). "
                 "If this is a slow-motion clip, re-run it with the capture frame rate (e.g. 240).")
    elif dur < 0.5 * lo:
        w.append(f"Foot plant to release took only {dur * 1000:.0f} ms; check the capture frame rate setting.")
    if q["pose_detected_fraction_window"] < 0.9:
        w.append(f"The pose model lost the pitcher in {100 * (1 - q['pose_detected_fraction_window']):.0f}% of "
                 "frames around the pitch; those positions were reconstructed or interpolated.")
    if q["key_joint_visibility_window"] < 0.5:
        w.append("The throwing arm or the lead foot is hard to see during the delivery (low landmark "
                 "visibility); film with the arm side toward the camera and avoid occlusions.")
    swaps = sum(q["swaps_repaired"].values())
    if swaps > 0.1 * q["frames"]:
        w.append(f"The pose model confused left and right in {swaps} frames (repaired automatically).")
    return w


# A real pitch's peak hand speed, relative to the Driveline median for the same view and frame rate. Below
# FAIL the clip has no release in it or is slow-motion played at its playback rate (all timing 4-8x off);
# below FAIL_NO_FP the same when foot plant could not be found either (a good sign the delivery is missing).
RELEASE_SPEED_FAIL = 0.3
RELEASE_SPEED_FAIL_NO_FP = 0.5
RELEASE_SPEED_WARN = 0.5


def release_check(prep: Prepared, kin: dict, ev: Events, ref: Reference) -> dict:
    t = prep.motion.t
    # bridged speed: when the arm is blurred out of tracking around release, the straight line across the
    # gap is the only (lower-bound) measure of the hand speed
    peak = release_hand_speed(t, kin.get("wrist_speed_bridged", kin["wrist_speed"]), ev.br)
    if ev.source.get("br") == "estimated":
        # release was extrapolated across a blur gap: the blur itself shows a fast arm (a slow-motion clip
        # is sharp), and the hand speed through release was never measured, so it is not judged
        return {"peak": peak, "typical": None, "ratio": None, "fail": False, "warn": False,
                "skipped": "release extrapolated across untracked frames"}
    table = ref.calibration.get("release_hand_speed") or {}
    bucket = fps_bucket(prep.quality["fps_effective"])
    view = "side" if prep.camera_view == "side" else "behind"
    if ev.source.get("fp") == "estimated":
        # the camera view comes from the stride at foot plant, so without a foot plant it is a guess:
        # compare with the faster (side-on) reference rather than let a wrong "behind" lower the bar
        view = max(table, key=lambda v: table[v].get(bucket, {}).get("median", 0.0), default=view)
    typical = table.get(view, {}).get(bucket, {}).get("median")
    ratio = peak / typical if typical and np.isfinite(peak) else None
    fail = ratio is not None and (ratio < RELEASE_SPEED_FAIL or (ratio < RELEASE_SPEED_FAIL_NO_FP and ev.source.get("fp") == "estimated"))
    return {"peak": peak, "typical": typical, "ratio": ratio, "fail": fail,
            "warn": ratio is not None and ratio < RELEASE_SPEED_WARN}


def release_failure_message(chk: dict) -> str:
    return (f"Couldn't find a full-speed pitch in this clip: the throwing hand peaks at {chk['peak']:.1f} leg lengths "
            f"per second, while pitchers in the Driveline data reach about {chk['typical']:.0f}. Either the clip does "
            "not include the release, or it is a slow-motion video that plays slowed down - then upload it again "
            "with Capture frame rate set to the rate it was filmed at (usually 120 or 240).")


def assemble(prep: Prepared, ev: Events, ref: Reference, opts: Options, video: dict) -> dict:
    kin = kinematics(prep.motion)
    raw = compute_metrics(prep.motion, kin, ev, ref.height_per_leg_length)
    t = prep.motion.t
    fps = prep.quality["fps_effective"]
    implausible = {k for k, v in raw.items() if not ref.plausible(k, v, fps)}
    raw = {k: None if k in implausible else v for k, v in raw.items()}

    body = None
    if opts.height_cm and opts.weight_kg:
        body = {"height_m": opts.height_cm / 100.0, "mass_kg": opts.weight_kg}
    # the models are trained on 60-240 fps clips; peak speeds read far lower at 30 fps
    predictions = predict(ref.models, raw, body) if ref.models and fps >= MIN_FPS_TO_PREDICT else []

    band_source = None
    velo_for_band = None
    if opts.velocity_mph:
        velo_for_band, band_source = opts.velocity_mph, "radar"
    else:
        vp = next((p for p in predictions if p["target"] == "pitch_speed_mph" and p["reportable"]), None)
        if vp:
            velo_for_band, band_source = vp["value"], "predicted"
    level = opts.level if opts.level in ("high_school", "college", "independent", "milb") else None
    metrics = ref.compare(raw, fps, unavailable=_unavailable_reasons(prep, ev, implausible), velo_mph=velo_for_band,
                          level=level, poorly_seen=poorly_seen(prep.motion, ev))

    warnings = _quality_warnings(prep, ev, ref)
    chk = release_check(prep, kin, ev, ref)
    if chk["warn"]:
        warnings.append(f"The throwing hand moves slower than any pitcher in the Driveline reference "
                        f"({chk['peak']:.1f} vs a typical {chk['typical']:.0f} leg lengths/s). If this is a slow-motion "
                        "clip that plays slowed down, re-run it with the capture frame rate; otherwise read the results "
                        "with caution.")
    if implausible:
        warnings.append(f"{len(implausible)} metric{'s were' if len(implausible) > 1 else ' was'} left out because the tracking "
                        "gave a value outside anything pitchers do: "
                        + ", ".join(METRIC_BY_KEY[k].label.lower() for k in METRIC_KEYS if k in implausible) + ".")
    torso_br = normalise_rotation(kin["torso_rot"], ev.fp)[ev.br]
    if np.isfinite(torso_br) and not (20.0 <= torso_br <= 220.0):
        warnings.append("At release the trunk does not face home in the reconstructed 3D pose; trunk "
                        "rotation metrics may be invalid (check the throwing-hand setting).")

    events = {}
    for name, k in ev.as_dict().items():
        events[name] = None if k is None else {
            "sample": int(k), "frame": int(prep.frame_index[k]), "t_s": float(t[k]),
            "ms_from_release": float((t[k] - t[ev.br]) * 1000.0), "source": ev.source.get(name, "auto")}

    result = {
        "analysis_version": __version__,
        "computed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "athlete": {"throws": prep.throws, "throws_detected_in_video": prep.throws_detected,
                    "height_cm": opts.height_cm, "weight_kg": opts.weight_kg, "level": opts.level,
                    "radar_velocity_mph": opts.velocity_mph},
        "video": video | {"fps_effective": fps, "samples": int(len(t)), "capture_fps_override": opts.capture_fps},
        "quality": prep.quality | {"warnings": warnings, "heading_known": prep.heading_known, "release_check": chk},
        "events": events,
        "event_summary": {k: round(v["ms_from_release"]) for k, v in events.items() if v and k != "br"},
        "metrics": metrics,
        "comparison_band": None if velo_for_band is None else {
            "velocity_mph": velo_for_band, "source": band_source, "band": velocity_band(velo_for_band)},
        "predictions": predictions,
        "series": _series(prep, kin, ev),
        # ms from release for every analysed sample: exact on variable-frame-rate clips, where
        # "sample / fps" is not
        "timeline_ms": [round(float(x), 1) for x in (t - t[ev.br]) * 1000.0],
    }
    result["findings"] = findings(metrics)
    result["report"] = {"source": "rules", "text": rules_report(result)}
    return result


# ------------------------------------------------------------------------------------------ running
def _analysis_size(track: PoseTrack) -> tuple[int, int]:
    return track.width, track.height


def _second_opinions(readable: Path, track: PoseTrack, opts: Options, info, ref: Reference, progress) -> tuple[list[PoseTrack], float | None]:
    """Extra pose passes over a badly tracked delivery (tracking.py). The strongest pose model is used whatever the
    first pass ran with: the stretch is short and this is where the weaker ones fail."""
    prior = load_prior(REFERENCE_DIR / tracking.PRIOR_FILE)
    if prior is None:
        return [], None
    t = np.arange(len(track.t)) / float(opts.capture_fps) if opts.capture_fps else track.t - track.t[0]
    progress(0.70, "Checking the tracking")
    # with the side unknown, whichever explains the motion better says when it happens
    sides = ("R", "L") if opts.throws == "auto" else (opts.throws,)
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
                            "clip to the pitch with the start/end fields.")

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
        raise AnalysisError(f"The clip has {len(track.t)} frames (limit {MAX_FRAMES}); trim it to the pitch.")
    track.extra, release_t = _second_opinions(readable, track, opts, info, ref, progress)
    track.save(analysis_dir / "pose.npz")

    progress(0.72, "Detecting events and computing metrics")
    try:
        prep = prepare(track, opts.throws, opts.alignment, opts.capture_fps, ref.calibration, release_t)
        kin = kinematics(prep.motion)
        ev = detect_events(prep.motion.t, kin, calib_for_view(ref.calibration, prep.camera_view))
    except PreprocessError as exc:
        raise AnalysisError(str(exc)) from exc
    except ValueError as exc:
        raise AnalysisError(f"Could not analyse the motion: {exc}") from exc

    video = info.as_dict() | {"decoded_path": readable.name, "analysis_size": list(_analysis_size(track))}
    result = assemble(prep, ev, ref, opts, video)
    if result["quality"]["release_check"]["fail"]:
        raise AnalysisError(release_failure_message(result["quality"]["release_check"]))

    progress(0.8, "Rendering key frames")
    result["keyframes"] = render_keyframes(readable, analysis_dir / "keyframes", prep.frame_index, prep.image_smooth,
                                           _analysis_size(track), prep.throws, ev.as_dict(), RENDER_MAX_SIDE,
                                           opts.trim_start_s, opts.trim_end_s, prep.measured)
    progress(0.83, "Rendering overlay video")
    size = render_overlay(readable, analysis_dir / "overlay.mp4", prep.frame_index, prep.image_smooth,
                          _analysis_size(track), prep.throws, info.fps, RENDER_MAX_SIDE,
                          opts.trim_start_s, opts.trim_end_s,
                          progress=lambda f: progress(0.83 + 0.16 * f, "Rendering overlay video"),
                          measured=prep.measured)
    result["overlay"] = {"file": "overlay.mp4", "fps": info.fps, "size": list(size), "frames": int(len(prep.motion.t))}
    result["processing_s"] = round(time.time() - started, 1)
    write_json(analysis_dir / "result.json", result)
    progress(1.0, "Done")
    return result


def recompute_with_events(analysis_dir: Path, opts: Options, input_path: Path, manual: dict[str, int | None]) -> dict:
    """Re-derive every metric with user-corrected event samples (no new pose estimation)."""
    ref = get_reference()
    prev = read_json(analysis_dir / "result.json")
    track = PoseTrack.load(analysis_dir / "pose.npz")
    prep = prepare(track, opts.throws, opts.alignment, opts.capture_fps, ref.calibration,
                   prev["quality"].get("tracking", {}).get("event_s"))
    n = len(prep.motion.t)
    kin = kinematics(prep.motion)
    old = {k: (v["sample"] if v else None) for k, v in prev["events"].items()}
    if any(old.get(k) is None and manual.get(k) is None for k in ("fp", "mer", "br")):
        raise ValueError("foot plant, max external rotation and release are required")
    # what the user set, now or in an earlier edit, stays; the rest follows from it
    fixed = {k: int(manual[k]) if manual.get(k) is not None else int(old[k]) for k in ("pkh", "fp", "mer", "br")
             if (manual.get(k) is not None and manual[k] != old.get(k))
             or (old.get(k) is not None and prev["events"][k]["source"] == "manual")}
    for name, v in fixed.items():
        if not 0 <= v < n:
            raise ValueError(f"{name} frame {v} is outside 0..{n - 1}")
    ev = detect_events(prep.motion.t, kin, calib_for_view(ref.calibration, prep.camera_view), fixed)
    validate_order(ev, n)
    readable = analysis_dir / prev["video"]["decoded_path"]
    if not readable.exists():
        readable = input_path
    result = assemble(prep, ev, ref, opts, prev["video"])
    result["keyframes"] = render_keyframes(readable, analysis_dir / "keyframes", prep.frame_index, prep.image_smooth,
                                           (track.width, track.height), prep.throws, ev.as_dict(), RENDER_MAX_SIDE,
                                           opts.trim_start_s, opts.trim_end_s, prep.measured)
    for k in ("overlay", "processing_s"):
        if k in prev:
            result[k] = prev[k]
    if prev.get("analysis_version") != __version__ and "overlay" in prev:
        # the skeleton in the old overlay came from the older tracking
        fps = prev["overlay"]["fps"]
        size = render_overlay(readable, analysis_dir / "overlay.mp4", prep.frame_index, prep.image_smooth,
                              (track.width, track.height), prep.throws, fps, RENDER_MAX_SIDE, opts.trim_start_s,
                              opts.trim_end_s, measured=prep.measured)
        result["overlay"] = {"file": "overlay.mp4", "fps": fps, "size": list(size), "frames": n}
    if prev.get("llm_report"):
        result["llm_report"] = prev["llm_report"] | {"stale": True}
    write_json(analysis_dir / "result.json", result)
    return result


def options_dict(opts: Options) -> dict:
    return asdict(opts)
