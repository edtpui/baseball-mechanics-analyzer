"""One ball-flight analysis: prepare (background for marking the field), calibrate (the user's marks), analyze
(track, fit, spin, tracer video), and re-fit with a release frame the user picked."""
from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .. import __version__
from ..config import RENDER_MAX_SIDE
from ..pipeline import AnalysisError
from ..storage import lock, read_json, write_json
from ..video_io import VideoError, open_readable
from .detect import Corridor, FrameCandidates, compute_background, detect, frame_times
from .geometry import (FT, IN, PITCHING_DISTANCES_FT, CalibrationError, Calibration, Camera, calibrate,
                       camera_view, plate_points, refine_with_image, rubber_points, zone_corners)
from .measure import remeasure
from .render import calibration_preview, render_tracer, seam_strip
from .spin import MIN_FPS as SPIN_MIN_FPS
from .spin import estimate_spin
from .track import build_tracklets, check_pitch, pitch_tracks
from .trajectory import (CATCH_Y_FT, LIFT_MODEL, SIZE_SCALE_MEAN, PitchFit, Setup, Track, Trajectory, clock_from_angle, fit_pitch,
                         metric_uncertainty, pitch_metrics)

log = logging.getLogger(__name__)
MAX_FLIGHT_FRAMES = 2400           # 10 s at 240 fps
TRACER_PRE_S = 0.35
TRACER_POST_S = 0.15
MAX_ATTEMPTS = 4                   # chains of ball sightings followed to a full fit before giving up
REMEASURE_MIN_SHARE = 0.6          # a re-measured track that keeps less of its frames than this has lost the ball
LOW_FPS = 100.0
MANUAL_MAX_SIZE_SHIFT = 0.25       # log: a picked release that needs ball sizes off by more than this is a mis-click
CATCHERS = ("auto", "none")
CATCH_RANGE_FT = (0.0, 30.0)


class FlightError(AnalysisError):
    """A user-facing failure of a ball-flight analysis."""


@dataclass
class FlightOptions:
    throws: str = "R"                       # R | L
    distance_ft: float = 60.5
    mound_in: float | None = None           # default by pitching distance
    zone_bottom_in: float = 18.0
    zone_top_in: float = 42.0
    capture_fps: float | None = None
    trim_start_s: float | None = None
    trim_end_s: float | None = None
    pitcher_height_in: float | None = None
    altitude_ft: float = 0.0
    catcher: str = "auto"                   # auto | none (the ball flies on past the plate)
    catch_ft: float | None = None           # glove or net, measured behind the back tip of the plate
    label: str = ""

    def validate(self) -> "FlightOptions":
        if self.throws not in ("R", "L"):
            raise ValueError("throws must be R or L")
        if self.catcher not in CATCHERS:
            raise ValueError("catcher must be auto or none")
        if not (30.0 <= self.distance_ft <= 70.0):
            raise ValueError("pitching distance must be between 30 and 70 ft")
        if self.mound_in is None:
            self.mound_in = PITCHING_DISTANCES_FT.get(self.distance_ft, 10.0)
        checks = {"mound_in": (0, 18), "zone_bottom_in": (6, 48), "zone_top_in": (18, 72), "capture_fps": (15, 2000),
                  "trim_start_s": (0, 36000), "trim_end_s": (0, 36000), "pitcher_height_in": (40, 90),
                  "altitude_ft": (-500, 12000), "catch_ft": CATCH_RANGE_FT}
        for name, (lo, hi) in checks.items():
            v = getattr(self, name)
            if v is not None and not (lo <= v <= hi):
                raise ValueError(f"{name} must be between {lo} and {hi}")
        if self.zone_top_in <= self.zone_bottom_in + 6:
            raise ValueError("the top of the zone must be at least 6 in above the bottom")
        if self.trim_start_s is not None and self.trim_end_s is not None and self.trim_end_s <= self.trim_start_s:
            raise ValueError("trim end must be after trim start")
        self.label = (self.label or "")[:120]
        return self

    @classmethod
    def from_dict(cls, d: dict) -> "FlightOptions":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known}).validate()

    def setup(self) -> Setup:
        return Setup(distance_ft=self.distance_ft, mound_in=float(self.mound_in), throws=self.throws,
                     zone_bottom_in=self.zone_bottom_in, zone_top_in=self.zone_top_in, altitude_ft=self.altitude_ft,
                     pitcher_height_in=self.pitcher_height_in, catcher=self.catcher != "none",
                     catch_ft=None if self.catcher == "none" else self.catch_ft)

    def calibrated_setup(self, rec: dict) -> Setup:
        """The setup with what was entered on the marking page, which is what the camera was solved with."""
        changes = {k: float(rec[k]) for k in ("distance_ft", "mound_in") if rec.get(k) is not None}
        if rec.get("catcher") in CATCHERS:          # calibrations made before the field existed have none
            changes |= {"catcher": rec["catcher"] != "none", "catch_ft": None if rec["catcher"] == "none" else rec.get("catch_ft")}
        return replace(self.setup(), **changes)


def options_dict(opts: FlightOptions) -> dict:
    return asdict(opts)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _readable(d: Path, meta: dict) -> Path:
    p = d / meta.get("video", {}).get("decoded_path", meta["input_file"])
    return p if p.exists() else d / meta["input_file"]


# ------------------------------------------------------------------------------------------ prepare
def prepare(d: Path, opts: FlightOptions, input_path: Path, progress: Callable[[float, str], None]) -> dict:
    """Probe and (if needed) transcode the clip, and build the people-removed background used for marking
    the field and for detection."""
    progress(0.02, "Reading video")
    try:
        readable, info = open_readable(input_path, d)
    except VideoError as exc:
        raise FlightError(f"Could not read the video: {exc}") from exc
    est = info.frame_count
    if opts.trim_start_s is not None or opts.trim_end_s is not None:
        a = opts.trim_start_s or 0.0
        b = opts.trim_end_s or info.duration_s
        est = int(max(0.0, b - a) * info.fps) if info.duration_s else info.frame_count
    if est > MAX_FLIGHT_FRAMES:
        raise FlightError(f"The selected range has about {est} frames (limit {MAX_FLIGHT_FRAMES}). Trim the clip to "
                          "the pitch (about 1 s before release to 0.5 s after the catch).")
    progress(0.05, "Building the background")
    try:
        bg, n = compute_background(readable, est, opts.trim_start_s, opts.trim_end_s,
                                   progress=lambda f: progress(0.05 + 0.9 * f, "Building the background"))
    except ValueError as exc:
        raise FlightError(str(exc)) from exc
    if n < 20:
        raise FlightError(f"The selected range has only {n} frames; a pitch needs at least 20.")
    cv2.imwrite(str(d / "background.png"), bg)
    cv2.imwrite(str(d / "background.jpg"), bg, [cv2.IMWRITE_JPEG_QUALITY, 92])
    first = next(iter(frame_times(readable, opts.trim_start_s, opts.trim_end_s, opts.capture_fps)))
    fps_eff = float(opts.capture_fps or info.fps)
    return {"video": info.as_dict() | {"decoded_path": readable.name, "frames_in_range": n,
                                       "first_frame": int(first[0]), "fps_effective": fps_eff}}


def frame_image(d: Path, meta: dict, index: int) -> np.ndarray:
    """Decoded frame `index` of the clip (frame numbers of the file, trim ignored)."""
    path = _readable(d, meta)
    for i, _, frame in frame_times(path, None, None, None):
        if i == index:
            return frame
        if i > index:
            break
    raise FlightError(f"frame {index} is not in the video")


# ------------------------------------------------------------------------------------------ calibrate
def _calibration_image(d: Path, meta: dict, source) -> np.ndarray:
    if source in (None, "background"):
        img = cv2.imread(str(d / "background.png"), cv2.IMREAD_COLOR)
        if img is None:
            raise FlightError("the background image is missing; upload the clip again")
        return img
    return frame_image(d, meta, int(source))


def solve_calibration(d: Path, meta: dict, body: dict, n_samples: int = 32) -> tuple[Calibration, dict]:
    """Camera from the user's marks, refined against the picture they marked on. Returns the calibration
    and the record stored in calibration.json."""
    opts = FlightOptions.from_dict(meta["options"])
    image = _calibration_image(d, meta, body.get("image", "background"))
    h, w = image.shape[:2]
    distance = float(body.get("distance_ft") or opts.distance_ft)
    mound = float(body["mound_in"]) if body.get("mound_in") is not None else float(opts.mound_in)
    num = lambda k: None if body.get(k) in (None, "") else float(body[k])   # noqa: E731
    height, ahead, side = num("camera_height_ft"), num("camera_ahead_ft"), num("camera_side_ft")
    rubber = body.get("rubber_px") or []
    catcher = body.get("catcher") or opts.catcher
    catch = num("catch_ft") if body.get("catcher") else opts.catch_ft
    if catcher not in CATCHERS or (catch is not None and not CATCH_RANGE_FT[0] <= catch <= CATCH_RANGE_FT[1]):
        raise CalibrationError("the glove or net must be 0 to 30 ft behind the plate")
    try:
        calib = calibrate(body["plate_px"], rubber, (w, h), distance, mound, camera_height_ft=height,
                          n_samples=n_samples, camera_ahead_ft=ahead, camera_side_ft=side)
    except (KeyError, TypeError) as exc:
        raise CalibrationError("mark all five corners of home plate, and both front corners of the rubber or the "
                               "camera's measured position") from exc
    refined, rinfo = refine_with_image(calib, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), n_samples=n_samples)
    cam = refined.camera
    record = {
        "plate_px": np.asarray(body["plate_px"], float).tolist(),
        "rubber_px": np.asarray(rubber, float).reshape(-1, 2).tolist(),
        "image": body.get("image", "background"), "image_size": [w, h], "distance_ft": distance, "mound_in": mound,
        "camera_height_ft": height, "camera_ahead_ft": ahead, "camera_side_ft": side,
        "catcher": catcher, "catch_ft": None if catcher == "none" else catch,
        "camera": cam.as_dict(), "rms_px": calib.rms_px,
        "residuals_px": calib.residuals_px.tolist(), "refinement": {k: v for k, v in rinfo.items()},
        "view": camera_view(cam, distance), "camera_position_ft": (cam.center / FT).tolist(), "hfov_deg": cam.hfov_deg,
        "computed_utc": _now(),
    }
    return refined, record


def overlay_lines(cam: Camera, distance_ft: float, mound_in: float, zone_bottom_in: float, zone_top_in: float) -> dict:
    """Projected outlines (image pixels) for the browser to draw over the marking image."""
    def proj(pts):
        uv, z = cam.project(pts)
        return None if np.any(z <= 0.05) else np.round(uv, 2).tolist()
    rb = rubber_points(distance_ft, mound_in)
    return {"plate": proj(plate_points()), "rubber": proj(np.vstack([rb, rb[::-1] + [0.0, 6 * IN, 0.0]])),
            "zone": proj(zone_corners(zone_bottom_in, zone_top_in)),
            "line": proj(np.array([[0.0, 17 * IN, 0.0], [0.0, distance_ft * FT, mound_in * IN]]))}


def calibrate_flight(d: Path, meta: dict, body: dict) -> dict:
    opts = FlightOptions.from_dict(meta["options"])
    refined, record = solve_calibration(d, meta, body, n_samples=0)
    with lock(d):
        write_json(d / "calibration.json", record)
    record["overlay"] = overlay_lines(refined.camera, record["distance_ft"], record["mound_in"], opts.zone_bottom_in,
                                      opts.zone_top_in)
    return record


def load_calibration(d: Path, meta: dict, n_samples: int = 32, rec: dict | None = None) -> Calibration:
    calib, _ = solve_calibration(d, meta, rec or read_json(d / "calibration.json"), n_samples=n_samples)
    return calib


def used_calibration(d: Path) -> dict:
    """The calibration the current result was computed with; the marks may have been changed since."""
    p = d / "calibration_used.json"
    return read_json(p if p.exists() else d / "calibration.json")


_MARKED = ("plate_px", "rubber_px", "distance_ft", "mound_in", "camera_height_ft", "camera_ahead_ft", "camera_side_ft",
           "catcher", "catch_ft")


def calibration_changed(d: Path) -> bool:
    """Marks or measurements edited since the result was computed. (Opening the marking page solves the old marks
    again, which changes nothing.)"""
    if not (d / "calibration_used.json").exists() or not (d / "calibration.json").exists():
        return False
    now_, used = read_json(d / "calibration.json"), read_json(d / "calibration_used.json")
    return any(not _same(now_.get(k), used.get(k)) for k in _MARKED)


def _same(a, b) -> bool:
    if isinstance(a, (list, float, int)) and isinstance(b, (list, float, int)):
        x, y = np.asarray(a, float), np.asarray(b, float)
        # the corners come back in the plate's order, not in the order they were clicked
        return x.shape == y.shape and np.allclose(np.sort(x, axis=0) if x.ndim else x, np.sort(y, axis=0) if y.ndim else y, atol=1e-3)
    return a == b


# ------------------------------------------------------------------------------------------ analyze
def _warnings(fps: float, pf: PitchFit, m: dict, calib_rec: dict, track: Track,
              spin_res, notes: list[str]) -> list[str]:
    w = list(notes)
    if fps < LOW_FPS:
        w.append(f"The clip runs at {fps:.0f} fps, so the ball was seen only {len(track)} times and the moment of release "
                 f"is known to about {1000 / fps:.0f} ms; 240 fps slow motion measures speed and break far better.")
    if fps < SPIN_MIN_FPS:
        w.append("Spin from the seams needs 240 fps; the spin axis and active spin shown come from the ball's movement.")
    if not pf.release_observed:
        w.append("The ball was not tracked out of the pitcher's hand, so the release distance could not anchor the "
                 "speed: it rests on the ball's apparent size (wider error). If you can see the release in the video, "
                 "step to it and use “Set release here”.")
    if calib_rec.get("view") == "behind_pitcher":
        w.append("Filmed from far behind the pitcher: the ball is small at both ends, so velocity, movement and spin "
                 "are less certain than with the phone a few feet from the release, on the arm side.")
    elif calib_rec.get("view") == "side":
        w.append("The camera is not along the pitching line; the method is built for a camera at the release or "
                 "behind home plate, so treat the numbers with caution.")
    if not calib_rec.get("refinement", {}).get("used"):
        w.append("The plate and rubber outlines could not be matched to the picture, so the marks were used exactly "
                 "as clicked; zoom in and re-mark them for a more precise calibration.")
    k = pf.fit.size_scale
    if abs(np.log(k / SIZE_SCALE_MEAN)) > 0.08:
        w.append(f"The ball's apparent size disagrees with the calibration by {100 * (k - 1):+.0f}% (lighting, blur "
                 "or a calibration error); the result relies on the release distance.")
    t_last = float(track.t[-1])
    y_last = pf.fit.traj.pos(t_last)[1] / FT
    if y_last > 8.0:
        w.append(f"The ball was last seen {y_last:.0f} ft in front of the plate; the plate location is extrapolated.")
    if spin_res is not None and not spin_res.ok and fps >= SPIN_MIN_FPS:
        w.append(f"Spin was not measured from the seams: {spin_res.reason}.")
    elif spin_res is not None and spin_res.ok and spin_res.confidence == "low":
        w.append("The seam fit is weak (blurry or small ball), so the seam-based spin is not shown.")
    return w


def _summary_lines(m: dict, spin_d: dict | None) -> list[str]:
    out = [f"{m['release_speed_mph']:.1f} mph"]
    if spin_d and spin_d.get("rpm"):
        out.append(f"{spin_d['rpm']:.0f} rpm, {spin_d['tilt_clock']}")
    if m.get("ivb_in") is not None:
        out.append(f"IVB {m['ivb_in']:.1f} in, HB {m['hb_arm_side_in']:.1f} in arm side")
    return out


def _spin_dict(sr) -> dict:
    d = {"ok": bool(sr.ok and sr.confidence in ("high", "medium")), "reason": sr.reason}
    if sr.ok:
        d.update(rpm=sr.rpm, axis_world=sr.axis_world, efficiency=sr.efficiency, gyro_deg=sr.gyro_deg,
                 active_rpm=sr.active_rpm, tilt_deg=sr.tilt_deg, tilt_clock=clock_from_angle(sr.tilt_deg),
                 axis_deg=(sr.tilt_deg + 180.0) % 360.0, frames=sr.frames, mean_score=sr.mean_score, margin=sr.margin,
                 confidence=sr.confidence, alternative_rpm=sr.alternative_rpm)
        if sr.confidence == "low":
            d["reason"] = "the seam fit is too weak to trust"
    return d


def _result(meta: dict, setup: Setup, calib: Calibration, calib_rec: dict, track: Track, pf: PitchFit,
            notes: list[str], spin_d: dict, spin_res, times: tuple[np.ndarray, np.ndarray]) -> dict:
    traj = pf.fit.traj
    t_rel = pf.release_time(traj)
    m = pitch_metrics(traj, setup, t_rel)
    if m.get("t_plate") is None:
        raise FlightError("The fitted flight never reaches the plate; check the calibration marks.")
    sd = metric_uncertainty(pf, track, calib.samples, setup)
    fps = _fps(times)
    res = {
        "analysis_version": __version__, "kind": "flight", "computed_utc": _now(),
        "setup": asdict(setup), "video": meta["video"] | {"fps_effective": round(fps, 3)},
        "calibration": {k: calib_rec.get(k) for k in ("view", "camera_position_ft", "hfov_deg", "rms_px", "residuals_px",
                                                      "refinement", "image", "camera_height_ft", "camera_ahead_ft", "camera_side_ft", "distance_ft",
                                                      "mound_in", "catcher", "catch_ft")},
        "pitch": m, "uncertainty": sd,
        "release": {"observed": pf.release_observed, "source": pf.release_source, "t": t_rel, "frame": _frame_at(times, t_rel)},
        "catch": {"used": pf.caught, "measured": setup.catch_ft is not None,
                  "behind_plate_ft": -CATCH_Y_FT if setup.catch_ft is None else setup.catch_ft},
        "spin": spin_d,
        "movement_spin": {"tilt_clock": m.get("movement_tilt_clock"), "tilt_deg": m.get("movement_tilt_deg"),
                          "axis_deg": m.get("movement_axis_deg"), "active_rpm_est": m.get("active_spin_est_rpm"),
                          "lift_model": LIFT_MODEL},
        "trajectory": traj.as_dict(),
        "fit": {"rms_px": pf.fit.rms_px, "points": int(len(track)), "inliers": int(pf.fit.inliers.sum()),
                "size_scale": pf.fit.size_scale, "first_frame": int(track.frame[0]), "last_frame": int(track.frame[-1]),
                "extension_prior_used": pf.fit.extension_prior_used, "catch_prior_used": pf.fit.catch_prior_used},
        "track": {"frame": [int(f) for f in track.frame], "u": np.round(track.uv[:, 0], 2).tolist(),
                  "v": np.round(track.uv[:, 1], 2).tolist(), "d": np.round(track.d, 2).tolist()},
    }
    res["quality"] = {"warnings": _warnings(fps, pf, m, calib_rec, track, spin_res, notes)}
    return res


def _fps(times: tuple[np.ndarray, np.ndarray]) -> float:
    """Frame rate from the typical spacing of the frames: a phone's slow-motion clip can run at normal speed
    before and after, which its average rate mixes in."""
    return float(1.0 / np.median(np.diff(times[1])))


def _frame_at(times: tuple[np.ndarray, np.ndarray], t: float) -> int:
    return int(times[0][np.argmin(np.abs(times[1] - t))])


def _save_track(d: Path, track: Track, times: tuple[np.ndarray, np.ndarray]) -> None:
    np.savez_compressed(d / "track.npz", frame=track.frame, t=track.t, uv=track.uv, d=track.d, sig_uv=track.sig_uv,
                        d_kind=track.d_kind, d_extra=track.d_extra, frame_index=times[0], frame_time=times[1])


def _load_track(d: Path, meta: dict, opts: FlightOptions) -> tuple[Track, tuple[np.ndarray, np.ndarray]]:
    """The measured track, and the number and time of every analysed frame."""
    with np.load(d / "track.npz") as z:
        track = Track(frame=z["frame"], t=z["t"], uv=z["uv"], d=z["d"], sig_uv=z["sig_uv"], d_kind=z["d_kind"],
                      d_extra=z["d_extra"] if "d_extra" in z else None)
        if "frame_time" in z:
            return track, (z["frame_index"], z["frame_time"])
    seen = [(i, t) for i, t, _ in frame_times(_readable(d, meta), opts.trim_start_s, opts.trim_end_s, opts.capture_fps)]
    return track, (np.array([i for i, _ in seen]), np.array([t for _, t in seen]))


def _render(d: Path, meta: dict, opts: FlightOptions, setup: Setup, calib: Calibration, res: dict, track: Track,
            times: tuple[np.ndarray, np.ndarray], progress: Callable[[float], None] | None = None) -> None:
    traj = Trajectory.from_dict(res["trajectory"])
    t_rel, t_pl = res["release"]["t"], res["pitch"]["t_plate"]
    # anchored to the first tracked frame, not the release, so frame numbers stay put when the release is edited
    first, last = _frame_at(times, float(track.t[0]) - TRACER_PRE_S), _frame_at(times, t_pl + TRACER_POST_S)
    measured = {int(f): (float(u), float(v)) for f, (u, v) in zip(track.frame, track.uv)}
    size, f0, n = render_tracer(_readable(d, meta), d / "tracer.mp4", calib.camera, traj, t_rel, t_pl, measured,
                                setup, float(meta["video"]["fps"]), RENDER_MAX_SIDE, opts.trim_start_s,
                                opts.trim_end_s, opts.capture_fps, first, last,
                                _summary_lines(res["pitch"], res["spin"]), progress)
    res["tracer"] = {"file": "tracer.mp4", "fps": float(meta["video"]["fps"]), "size": list(size), "first_frame": f0,
                     "frames": n}


def _not_found(frames: list[FrameCandidates], fps: float, reason: str | None) -> str:
    """What to tell the user when no pitch came out."""
    if reason:
        msg = f"Something was followed toward the plate, but its flight is not a possible pitch ({reason}), so no numbers are shown. "
    else:
        msg = "No ball flight from the mound to the plate was found. "
    seen = sum(len(f.cands) > 0 for f in frames)
    if fps < LOW_FPS:
        msg += (f"This clip runs at {fps:.0f} fps: a pitch is in the air for only about {0.42 * fps:.0f} frames and the ball is "
                "smeared in each of them. Film in slow motion (240 fps) in bright light if you can. Also check ")
    else:
        msg += "Check "
    msg += ("that the clip contains the whole pitch, that the ball stands out from what is behind it, and that home plate and "
            "the rubber were marked on the right corners.")
    if seen < 5:
        msg += " Hardly anything moved between the mound and the plate in this clip; a trim that cuts the pitch off does that."
    return msg


def _follow(path: Path, bg: np.ndarray, cam: Camera, setup: Setup, opts: FlightOptions, corridor: Corridor, track0: Track,
            fit0, t_end: float):
    """Re-measure the ball along its first rough fit, then along the better one that gives. Returns (track, pitch
    fit, spin patches), or the reason why the result is not a possible pitch."""
    y_rel = (setup.distance_ft - setup.extension_prior_ft) * FT
    why = "the ball could not be measured"
    best = None
    traj, track = fit0.traj, track0
    for _ in range(3):
        meas = remeasure(path, bg, traj, cam, track, opts.capture_fps, opts.trim_start_s, opts.trim_end_s,
                         y_release_max=y_rel + 2.5 * FT, y_end=-corridor.back, y_body_max=y_rel - 2.0 * FT)
        if len(meas.track) < max(8, REMEASURE_MIN_SHARE * len(track0)):
            break
        try:
            pf = fit_pitch(meas.track, cam, setup, init=traj, t_clip_end=t_end)
        except (ValueError, np.linalg.LinAlgError) as exc:
            why = str(exc)
            break
        ok, reason = check_pitch(pf.fit, meas.track, setup, pf.release_time(pf.fit.traj))
        if not ok:
            why = reason
            break
        grown = best is None or len(meas.track) > len(best[0]) + 2
        best = (meas.track, pf, meas.patches)
        traj, track = pf.fit.traj, meas.track
        if not grown:
            break
    if best is None and len(track0) >= 8:            # the detections themselves, less precisely centred and sized
        try:
            pf = fit_pitch(track0, cam, setup, init=fit0.traj, t_clip_end=t_end)
            ok, reason = check_pitch(pf.fit, track0, setup, pf.release_time(pf.fit.traj))
            if ok:
                best = (track0, pf, {})
        except (ValueError, np.linalg.LinAlgError):
            pass
    return best or why


def analyze(d: Path, meta: dict, progress: Callable[[float, str], None] = lambda f, s: None) -> dict:
    started = time.time()
    opts = FlightOptions.from_dict(meta["options"])
    if not (d / "calibration.json").exists():
        raise FlightError("Mark home plate and the rubber first.")
    progress(0.02, "Loading the calibration")
    calib_rec = read_json(d / "calibration.json")
    setup = opts.calibrated_setup(calib_rec)
    try:
        calib = load_calibration(d, meta, rec=calib_rec)
    except CalibrationError as exc:
        raise FlightError(f"The calibration no longer solves: {exc}") from exc
    cam = calib.camera
    bg = cv2.imread(str(d / "background.png"), cv2.IMREAD_COLOR)
    if bg is None or (bg.shape[1], bg.shape[0]) != (cam.width, cam.height):
        raise FlightError("The background image is missing or has a different size; upload the clip again.")
    path = _readable(d, meta)
    n_est = int(meta["video"].get("frames_in_range") or meta["video"]["frame_count"])

    progress(0.05, "Finding the ball")
    corridor = Corridor(cam, setup.distance_ft, setup.catch_ft)
    try:
        frames = detect(path, corridor, bg, opts.trim_start_s, opts.trim_end_s, opts.capture_fps, n_est,
                        progress=lambda f: progress(0.05 + 0.45 * f, "Finding the ball"))
    except ValueError as exc:
        raise FlightError(str(exc)) from exc
    if len(frames) < 5:
        raise FlightError("The selected range contains no frames." if not frames else "The selected range is too short.")
    times = np.array([f.index for f in frames]), np.array([f.t for f in frames])
    fps = _fps(times)
    progress(0.52, "Tracking the ball")
    found, reason = None, None
    chains = pitch_tracks(frames, build_tracklets(frames, cam.width, cam.height), cam, setup)
    for _, (track0, fit0, notes) in zip(range(MAX_ATTEMPTS), chains):
        progress(0.58, "Measuring the ball in every frame")
        found = _follow(path, bg, cam, setup, opts, corridor, track0, fit0, frames[-1].t)
        if not isinstance(found, str):
            break
        found, reason = None, reason or found
    if found is None:
        raise FlightError(_not_found(frames, fps, reason))
    track, pf, patches = found
    progress(0.70, "Reading the spin from the seams")
    spin_res = estimate_spin(patches, cam, pf.fit.traj, fps)
    spin_d = _spin_dict(spin_res)
    if spin_res.ok:
        try:
            spin_d["strip"] = "seams.jpg"
            spin_d["strip_frames"] = seam_strip(patches, spin_res.orientations, d / "seams.jpg")
        except Exception as exc:  # noqa: BLE001 - the picture is a diagnostic, not a result
            log.warning("seam strip failed: %s", exc)
            spin_d.pop("strip", None)
    progress(0.80, "Computing uncertainty")
    res = _result(meta, setup, calib, calib_rec, track, pf, notes, spin_d, spin_res, times)
    progress(0.84, "Rendering the tracer video")
    _render(d, meta, opts, setup, calib, res, track, times, progress=lambda f: progress(0.84 + 0.15 * f, "Rendering the tracer video"))
    res["processing_s"] = round(time.time() - started, 1)
    with lock(d):
        _save_track(d, track, times)
        write_json(d / "calibration_used.json", calib_rec)
        write_json(d / "result.json", res)
    progress(1.0, "Done")
    return res


def recompute_release(d: Path, meta: dict, frame: int | None) -> dict:
    """Re-fit with the release at a frame the user picked (None: back to automatic), with the camera of the
    analysis, not with marks changed since. A frame that cannot be the release leaves the result as it is."""
    with lock(d):
        opts = FlightOptions.from_dict(meta["options"])
        prev = read_json(d / "result.json")
        calib_rec = used_calibration(d)
        setup = opts.calibrated_setup(calib_rec)
        calib = load_calibration(d, meta, rec=calib_rec)
        track, times = _load_track(d, meta, opts)
        t_manual = None
        if frame is not None:
            t_manual = float(np.interp(int(frame), *times))
            if t_manual >= track.t[0] + 0.5 * (track.t[-1] - track.t[0]):
                raise ValueError("the release must be before the ball's flight")
        pf = fit_pitch(track, calib.camera, setup, init=Trajectory.from_dict(prev["trajectory"]), t_release_manual=t_manual,
                       caught=bool((prev.get("catch") or {}).get("used", False)))
        ok, why = check_pitch(pf.fit, pf.track, setup, pf.release_time(pf.fit.traj))
        if t_manual is not None:
            extension = setup.distance_ft - pf.fit.traj.pos(t_manual)[1] / FT
            if not ok or not 2.0 <= extension <= 9.0 or abs(np.log(pf.fit.size_scale)) > MANUAL_MAX_SIZE_SHIFT:
                seen = int(track.frame[0]) - int((prev.get("tracer") or {}).get("first_frame", 0)) + 1
                raise ValueError(f"the ball's flight does not fit a release at that frame. The ball was first measured at frame {seen} "
                                 "of this video; pick the frame just before it left the hand")
        elif not ok:
            raise FlightError(f"The automatic fit is not a possible pitch ({why}); run the analysis again.")
        res = _result(meta, setup, calib, calib_rec, track, pf, [], prev.get("spin") or {}, None, times)
        _render(d, meta, opts, setup, calib, res, track, times)
        res["processing_s"] = prev.get("processing_s")
        write_json(d / "result.json", res)
        return res
