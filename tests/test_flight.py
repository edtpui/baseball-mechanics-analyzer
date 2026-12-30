"""Ball-flight analysis: calibration, photometric refinement, trajectory fit and metrics, ball measurement,
seam spin, and the full upload -> mark -> analyze -> release-override flow on a synthetic clip.

The synthetic clips (tests/flight_synth.py) integrate a pitch with drag and Magnus lift and ray-trace a
seamed ball whose seam curve and stitching differ from the estimator's model."""
import time

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from flight_synth import (BallTexture, Scene, behind_pitcher_camera, behind_plate_camera, curveball,
                          field_background, fastball, look_at, pitchlab_camera, polygon_coverage, release_camera,
                          render_clip)
from pitchlab.flight import pipeline
from pitchlab.flight.blob import KIND_MINOR, crop_at, measure_crop, on_body, refine_small
from pitchlab.flight.detect import (AREA, D, DKIND, MAX_CANDIDATES, NCOL, PEAK, REFINED, U, V, FrameCandidates,
                                    _cap_candidates, brightness_gain)
from pitchlab.flight.geometry import (FT, IN, MPH, CalibrationError, Camera, calibrate, camera_view, plate_points,
                                      _soft_coverage, refine_with_image, rubber_points)
from pitchlab.flight.jobs import FlightJobs
from pitchlab.flight.measure import _resting
from pitchlab.flight.pipeline import FlightError, FlightOptions
from pitchlab.flight.spin import estimate_spin
from pitchlab.flight.track import build_tracklets, check_pitch, plausible, select_track
from pitchlab.flight.trajectory import (Setup, Track, Trajectory, clock_from_angle, fit_pitch, fit_trajectory,
                                        metric_uncertainty, pitch_metrics)
from pitchlab.storage import read_json, write_json
from pitchlab.video_io import H264Writer


def marks(cam: Camera, distance_ft=60.5, mound_in=10.0):
    return cam.project(plate_points())[0], cam.project(rubber_points(distance_ft, mound_in))[0]


def true_metrics(pitch, setup=Setup()):
    tp = pitch.plate_time()
    ts = np.linspace(0, tp, 200)
    P, _ = pitch.at(ts)
    A = np.column_stack([np.ones_like(ts), ts, 0.5 * ts * ts])
    coef = np.linalg.lstsq(A, P, rcond=None)[0]
    return pitch_metrics(Trajectory(0.0, coef[0], coef[1], coef[2]), setup, 0.0)


# ------------------------------------------------------------------------------------------ geometry
@pytest.mark.parametrize("make_cam,view", [(behind_plate_camera, "behind_plate"), (behind_pitcher_camera, "behind_pitcher")])
def test_calibration_recovers_the_camera_from_marks_in_any_order(make_cam, view):
    cam = make_cam()
    plate, rubber = marks(cam)
    order = [3, 0, 4, 2, 1]
    c = calibrate(plate[order], rubber[::-1], (cam.width, cam.height), 60.5, 10.0, n_samples=4)
    assert c.camera.f == pytest.approx(cam.f, rel=0.002)
    assert np.allclose(c.camera.center, cam.center, atol=0.01)
    assert c.rms_px < 0.05
    assert c.view() == view == camera_view(cam, 60.5)
    assert len(c.samples) == 4
    # the marks come back reordered to the plate's corner order: back tip first
    assert np.allclose(c.plate_px[0], plate[0], atol=1e-6)


def _tape(cam, rng=None, noise=(0.0, 0.0)):
    """The camera's tape-measured position, as the marking page asks for it."""
    rng = rng or np.random.default_rng(0)
    C = cam.center / FT
    return dict(camera_height_ft=C[2] + rng.normal(0, noise[0]), camera_ahead_ft=60.5 - C[1] + rng.normal(0, noise[1]),
                camera_side_ft=C[0] + rng.normal(0, noise[1]))


def test_release_view_calibrates_from_the_plate_and_a_tape_measure():
    """PitchLab's set-up: the rubber is beside the camera, so the plate plus the measured camera position
    fix the camera, and the plate's outline sharpens it."""
    cam = release_camera()
    plate, rubber = marks(cam)
    assert not np.all((rubber > 0) & (rubber < [cam.width, cam.height]))      # rubber out of the picture
    gray = cv2.cvtColor(field_background(cam, 60.5, 10.0), cv2.COLOR_BGR2GRAY)
    errs = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        c = calibrate(plate + rng.normal(0, 1.0, (5, 2)), [], (cam.width, cam.height), 60.5, 10.0, n_samples=0,
                      **_tape(cam, rng, (1.5 / 12, 3 / 12)))
        r, info = refine_with_image(c, gray, n_samples=0)
        assert info["used"], info
        assert r.view() == "release"
        errs.append(abs(r.camera.f / cam.f - 1))
        assert np.linalg.norm(r.camera.center - cam.center) < 0.4
    assert max(errs) < 0.015          # 2-3% too short when the plate's coverage was approximated


def test_thin_outlines_are_covered_exactly():
    """From the mound the plate is a 37 x 3 px sliver: the renderer has to paint, and the calibration has to expect,
    its true area. A picture softer or sharper than usual must not move the camera."""
    cam = pitchlab_camera()
    uv = cam.project(plate_points())[0]
    area = cv2.contourArea(uv.astype(np.float32))
    lo = np.floor(uv.min(axis=0)).astype(int) - 8
    w, h = np.ceil(np.ptp(uv, axis=0)).astype(int) + 17
    exact = polygon_coverage(uv, lo[0], lo[1], w, h, sub=64)
    assert exact.sum() == pytest.approx(area, rel=0.01)
    ys, xs = np.mgrid[0:h, 0:w]
    soft = _soft_coverage(uv, np.column_stack([xs.ravel() + lo[0] + 0.5, ys.ravel() + lo[1] + 0.5]), 0.8).reshape(h, w)
    assert soft.sum() == pytest.approx(area, rel=0.01)
    assert np.abs(soft - cv2.GaussianBlur(exact, (0, 0), 0.8)).max() < 0.05
    gray = cv2.cvtColor(field_background(cam, 60.5, 10.0), cv2.COLOR_BGR2GRAY)
    plate = uv + np.random.default_rng(3).normal(0, 0.8, (5, 2))
    c = calibrate(plate, [], (cam.width, cam.height), 60.5, 10.0, n_samples=0, **_tape(cam))
    for blur in (0.4, 1.0):
        r, info = refine_with_image(c, cv2.GaussianBlur(gray, (0, 0), blur), n_samples=0)
        assert info["used"], info
        assert r.camera.f == pytest.approx(cam.f, rel=0.015)
        assert abs(r.camera.center[2] - cam.center[2]) < 2 * IN


def test_calibration_rejects_bad_marks():
    cam = behind_plate_camera()
    plate, rubber = marks(cam)
    size = (cam.width, cam.height)
    with pytest.raises(CalibrationError):
        calibrate(plate[:4], rubber, size)
    with pytest.raises(CalibrationError):
        calibrate(plate, rubber[:1], size)
    with pytest.raises(CalibrationError):
        calibrate(np.full((5, 2), 500.0), rubber, size)                 # all on one spot
    bad = plate.copy()
    bad[2] = np.nan
    with pytest.raises(CalibrationError):
        calibrate(bad, rubber, size)
    with pytest.raises(CalibrationError):
        calibrate(plate, rubber, size, distance_ft=90.0)
    with pytest.raises(CalibrationError):                                   # no rubber and no tape
        calibrate(plate, [], size, camera_height_ft=4.0)


def test_photometric_refinement_sharpens_a_rough_calibration():
    """Clicks off by 1.5 px: the outline match brings the focal length (and every speed with it) close."""
    cam = behind_plate_camera()
    gray = cv2.cvtColor(field_background(cam, 60.5, 10.0), cv2.COLOR_BGR2GRAY)
    plate, rubber = marks(cam)
    errs_click, errs_ref = [], []
    for seed in range(2):
        rng = np.random.default_rng(seed)
        c = calibrate(plate + rng.normal(0, 1.5, (5, 2)), rubber + rng.normal(0, 1.5, (2, 2)), (cam.width, cam.height),
                      60.5, 10.0, n_samples=0)
        r, info = refine_with_image(c, gray, n_samples=4)
        assert info["used"], info
        errs_click.append(abs(c.camera.f / cam.f - 1))
        errs_ref.append(abs(r.camera.f / cam.f - 1))
        world = np.vstack([plate_points(), rubber_points(60.5, 10.0)])
        assert np.abs(r.camera.project(world)[0] - np.vstack([plate, rubber])).max() < 1.2
    assert max(errs_ref) < 0.015
    assert np.mean(errs_ref) < np.mean(errs_click)


def test_refinement_declines_when_the_picture_has_no_field():
    cam = behind_plate_camera()
    plate, rubber = marks(cam)
    c = calibrate(plate, rubber, (cam.width, cam.height), 60.5, 10.0, n_samples=0)
    flat = np.full((cam.height, cam.width), 90, np.uint8)
    r, info = refine_with_image(c, flat)
    assert not info["used"] and info["reason"]
    assert r is c


# ------------------------------------------------------------------------------------------ trajectory
def _track_from_truth(pitch, cam, fps=240.0, noise=0.6, size_bias=1.0, start=0.011, seed=0, end_y=17 * IN):
    rng = np.random.default_rng(seed)
    t = np.arange(start, pitch.plate_time(end_y), 1 / fps)
    P, _ = pitch.at(t)
    uv, z = cam.project(P)
    d = 2 * cam.f * 1.45 * IN / z
    keep = (uv[:, 0] > 0) & (uv[:, 0] < cam.width) & (uv[:, 1] > 0) & (uv[:, 1] < cam.height)
    t, uv, d = t[keep], uv[keep], d[keep]
    return Track(frame=np.arange(len(t)), t=t, uv=uv + rng.normal(0, noise, uv.shape),
                 d=d * size_bias * (1 + rng.normal(0, 0.02, len(d))), sig_uv=np.full(len(t), 0.7),
                 d_kind=np.full(len(t), KIND_MINOR))


@pytest.mark.parametrize("pitch_fn", [fastball, curveball])
def test_fit_recovers_velocity_and_movement(pitch_fn):
    pitch, cam = pitch_fn(), behind_plate_camera()
    track = _track_from_truth(pitch, cam)
    pf = fit_pitch(track, cam, Setup())
    m = pitch_metrics(pf.fit.traj, Setup(), pf.release_time(pf.fit.traj))
    mt = true_metrics(pitch)
    assert pf.release_observed
    assert m["release_speed_mph"] == pytest.approx(mt["release_speed_mph"], abs=1.5)
    assert m["plate_speed_mph"] == pytest.approx(mt["plate_speed_mph"], abs=1.5)
    assert m["ivb_in"] == pytest.approx(mt["ivb_in"], abs=1.5)
    assert m["hb_in"] == pytest.approx(mt["hb_in"], abs=1.5)
    assert m["plate_x_in"] == pytest.approx(mt["plate_x_in"], abs=1.0)
    assert m["plate_z_in"] == pytest.approx(mt["plate_z_in"], abs=1.5)
    assert abs((m["movement_tilt_deg"] - mt["movement_tilt_deg"] + 180) % 360 - 180) < 8


def test_release_anchor_survives_a_size_bias():
    """Ball sizes 6% off: anchored at the seen release, the speed barely moves."""
    pitch, cam = fastball(), behind_plate_camera()
    v_true = np.linalg.norm(pitch.vel[0]) / MPH
    for bias in (0.94, 1.06):
        pf = fit_pitch(_track_from_truth(pitch, cam, size_bias=bias), cam, Setup())
        m = pitch_metrics(pf.fit.traj, Setup(), pf.release_time(pf.fit.traj))
        assert pf.release_observed
        assert m["release_speed_mph"] == pytest.approx(v_true, abs=2.0)


def test_catch_anchors_the_far_end_filmed_from_behind_the_release():
    """PitchLab's view: the ball flies straight away from the lens and sizes 8% off would put the speed out by
    as much. Followed into the glove (just behind the plate) with video after it, the catch fixes the far end."""
    for pitch in (fastball(), curveball()):
        cam = pitchlab_camera()
        assert camera_view(cam, 60.5) == "release"
        track = _track_from_truth(pitch, cam, size_bias=0.92, end_y=-2 * FT)
        pf = fit_pitch(track, cam, Setup(), t_clip_end=track.t[-1] + 0.1)
        assert pf.caught and pf.fit.catch_prior_used
        m = pitch_metrics(pf.fit.traj, Setup(), pf.release_time(pf.fit.traj))
        mt = true_metrics(pitch)
        assert m["release_speed_mph"] == pytest.approx(mt["release_speed_mph"], abs=2.5)
        assert m["ivb_in"] == pytest.approx(mt["ivb_in"], abs=1.5)
        free = fit_pitch(track, cam, Setup(), caught=False).fit.traj
        assert abs(np.linalg.norm(free.vel(0.0)) / MPH - mt["release_speed_mph"]) > abs(m["release_speed_mph"] - mt["release_speed_mph"])


def test_catch_is_not_assumed_when_the_track_ends_some_other_way():
    pitch, cam = fastball(), pitchlab_camera()
    track = _track_from_truth(pitch, cam, end_y=-2 * FT)
    assert not fit_pitch(track, cam, Setup(), t_clip_end=track.t[-1]).caught          # the video ran out
    assert not fit_pitch(track, cam, Setup()).caught                                   # clip end unknown
    lost = _track_from_truth(pitch, cam, end_y=20 * FT)                                # lost 20 ft short
    assert not fit_pitch(lost, cam, Setup(), t_clip_end=lost.t[-1] + 0.1).caught
    plate_cam = behind_plate_camera()                                                  # not a release view
    track = _track_from_truth(pitch, plate_cam)
    assert not fit_pitch(track, plate_cam, Setup(), t_clip_end=track.t[-1] + 0.1).caught


def test_no_catcher_and_a_measured_catch():
    cam, pitch = pitchlab_camera(), fastball()
    track = _track_from_truth(pitch, cam, end_y=-6 * FT)
    end = track.t[-1] + 0.1
    assert not fit_pitch(track, cam, Setup(catcher=False), t_clip_end=end).caught
    taped = fit_pitch(track, cam, Setup(catch_ft=6.0), t_clip_end=end)
    assert taped.caught
    v = [pitch_metrics(pf.fit.traj, Setup(), pf.release_time(pf.fit.traj))["release_speed_mph"]
         for pf in (taped, fit_pitch(track, cam, Setup(), caught=True))]
    assert abs(v[0] - 90.0) < 1.5 and v[1] < v[0] - 1.0       # assuming the usual glove 4 ft short costs speed


def test_release_time_does_not_depend_on_the_frame_rate():
    """The ball comes clear of the hand a hundredth of a second after release at any frame rate."""
    for make_cam in (behind_plate_camera, pitchlab_camera):
        cam, pitch = make_cam(), fastball()
        true_ext = 60.5 - pitch.pos[0, 1] / FT
        for fps in (240.0, 60.0):
            track = _track_from_truth(pitch, cam, fps=fps, start=0.010 + 0.5 / fps, noise=0.4,
                                      end_y=0.0 if make_cam is behind_plate_camera else -2 * FT)
            pf = fit_pitch(track, cam, Setup(), t_clip_end=track.t[-1] + 0.1)
            m = pitch_metrics(pf.fit.traj, Setup(), pf.release_time(pf.fit.traj))
            assert pf.release_observed
            assert abs(pf.t_release) < 0.002
            assert m["extension_ft"] == pytest.approx(true_ext, abs=1.0)
            assert m["ivb_in"] == pytest.approx(true_metrics(pitch)["ivb_in"], abs=2.0)


def test_balls_read_too_small_are_not_a_missed_release():
    """Sizes 13% small put the first point behind the rubber, where only a size error can put it."""
    pitch, cam = fastball(), behind_plate_camera()
    pf = fit_pitch(_track_from_truth(pitch, cam, size_bias=0.87), cam, Setup())
    assert pf.release_observed
    assert np.linalg.norm(pf.fit.traj.vel(0.0)) / MPH == pytest.approx(90.0, abs=3.0)


def test_manual_release_leaves_out_the_frames_in_the_hand():
    pitch, cam = fastball(), pitchlab_camera()
    t = np.arange(-8, 130) / 240.0
    t = t[t < pitch.plate_time(-2 * FT)]
    P = np.array([pitch.at(x)[0][0] if x > 0 else pitch.pos[0] + pitch.vel[0] * x * (1 + x / 0.06) for x in t])
    uv, z = cam.project(P)
    rng = np.random.default_rng(0)
    track = Track(np.arange(len(t)), t, uv + rng.normal(0, 0.4, uv.shape), 2 * cam.f * 1.45 * IN / z, np.full(len(t), 0.5),
                  np.full(len(t), KIND_MINOR))
    pf = fit_pitch(track, cam, Setup(), t_release_manual=0.0, t_clip_end=t[-1] + 0.1)
    m = pitch_metrics(pf.fit.traj, Setup(), pf.release_time(pf.fit.traj))
    assert len(pf.track) == len(t) - 8
    assert m["release_speed_mph"] == pytest.approx(90.0, abs=2.0)          # 15 mph low with them


def test_an_assumed_extension_is_not_reported_as_certain():
    pitch, cam = fastball(), behind_plate_camera()
    track = _track_from_truth(pitch, cam, start=0.12)
    pf = fit_pitch(track, cam, Setup(), observed=False)
    sd = metric_uncertainty(pf, track, [cam] * 5, Setup())
    assert not pf.release_observed and 0.5 < sd["extension_ft"] < 1.1
    seen = _track_from_truth(pitch, cam)
    assert metric_uncertainty(fit_pitch(seen, cam, Setup()), seen, [cam] * 5, Setup())["extension_ft"] > 0.3


def test_manual_release_anchors_a_late_track():
    pitch, cam = fastball(), behind_plate_camera()
    track = _track_from_truth(pitch, cam, start=0.06)        # first 14 frames of the flight missing
    pf = fit_pitch(track, cam, Setup(), t_release_manual=0.0)
    assert pf.release_source == "manual" and pf.release_observed
    m = pitch_metrics(pf.fit.traj, Setup(), pf.release_time(pf.fit.traj))
    assert m["release_speed_mph"] == pytest.approx(np.linalg.norm(pitch.vel[0]) / MPH, abs=2.0)


def test_a_motionless_blob_is_never_taken_for_the_ball():
    """Something sitting on one pixel (a planted foot) fits 'a pitch straight down a camera ray'; the
    tracker must not pick it."""
    cam = behind_plate_camera()
    rows = []
    for k in range(60):
        c = np.zeros((1, NCOL))
        c[0, [U, V, D, PEAK, AREA, REFINED, DKIND]] = [955.0, 520.0, 6.0, 40.0, 28.0, 1.0, KIND_MINOR]
        rows.append(FrameCandidates(index=k, t=k / 240, cands=c))
    tracklets = build_tracklets(rows, cam.width, cam.height)
    assert tracklets and len(tracklets[0].nodes) == 60
    assert select_track(rows, tracklets, cam, Setup()) is None


def _rows(track, extra=None):
    """Detections of a track as candidate frames, with further candidates [(first, last, u, v)] standing still."""
    out = []
    for k, (uv, d) in enumerate(zip(track.uv, track.d)):
        pts = [(*uv, d)] if np.isfinite(d) else []
        pts += [(u, v, 6.0) for a, b, u, v in extra or [] if a <= k <= b]
        c = np.zeros((len(pts), NCOL))
        for row, p in zip(c, pts):
            row[[U, V, D]] = p
            row[[PEAK, AREA, REFINED, DKIND]] = 40.0, 28.0, 1.0, KIND_MINOR
        out.append(FrameCandidates(index=int(track.frame[k]), t=float(track.t[k]), cands=c))
    return out


def test_the_ball_is_found_among_longer_motionless_chains():
    """A pitcher who stood still is part of the background picture and leaves dozens of motionless blobs, each seen
    for longer than the ball: at 60 fps the ball ranked 20th of 123."""
    cam = pitchlab_camera()
    track = _track_from_truth(fastball(), cam, fps=60.0, end_y=0.0)
    still = [(0, len(track) - 1, 100.0 + 40 * k, 300.0) for k in range(20)]
    rows = _rows(track, still)
    got = select_track(rows, build_tracklets(rows, cam.width, cam.height), cam, Setup())
    assert got is not None and len(got[0]) >= len(track) - 2


def test_the_two_halves_of_a_flight_are_joined():
    """Seen from behind the plate the ball disappears in front of the pitcher for a while."""
    cam = behind_plate_camera()
    track = _track_from_truth(fastball(), cam, noise=0.3, end_y=2 * FT)
    track.d[30:55] = np.nan
    rows = _rows(track)
    got = select_track(rows, build_tracklets(rows, cam.width, cam.height), cam, Setup())
    assert got is not None and got[0].frame[0] < 5 and got[0].frame[-1] > len(track) - 5


def test_a_chain_that_starts_on_something_still_is_trimmed():
    cam = pitchlab_camera()
    track = _track_from_truth(fastball(), cam, noise=0.3, end_y=0.0)
    track.uv[:6] = track.uv[5]
    rows = _rows(track)
    got = select_track(rows, build_tracklets(rows, cam.width, cam.height), cam, Setup())
    assert got is not None and len(got[0]) >= len(track) - 12


def test_crowded_frames_lose_their_motionless_blobs_first():
    track = _track_from_truth(fastball(), pitchlab_camera(), end_y=0.0)
    rows = _rows(track, [(0, len(track), 10.0 + 12 * k, 50.0) for k in range(60)])
    for r in rows:
        r.cands[0, [PEAK, AREA]] = 12.0, 5.0                     # the ball is the weakest thing in the picture
    _cap_candidates(rows)
    assert all(len(r.cands) <= MAX_CANDIDATES for r in rows)
    assert all(np.hypot(*(r.cands[:, [U, V]] - uv).T).min() < 1e-6 for r, uv in zip(rows, track.uv))


def test_brightness_correction_ignores_people_but_follows_the_light():
    rng = np.random.default_rng(0)
    bg = np.repeat(rng.choice([60, 120, 210], 3000)[:, None], 3, axis=1).astype(np.uint8)
    img = bg.copy()
    img[:900] = 90                                               # the pitcher covers 30% of the pixels
    assert brightness_gain(img, bg) == pytest.approx(1.0, abs=0.001)
    assert brightness_gain((img * 0.9).astype(np.uint8), bg) == pytest.approx(1 / 0.9, rel=0.01)


def test_impossible_results_are_refused():
    cam, pitch = pitchlab_camera(), fastball()
    track = _track_from_truth(pitch, cam, end_y=-2 * FT)
    pf = fit_pitch(track, cam, Setup(), t_clip_end=track.t[-1] + 0.1)
    assert check_pitch(pf.fit, track, Setup(), pf.release_time(pf.fit.traj))[0]
    still = Track(track.frame, track.t, np.random.default_rng(0).normal(0, 0.8, track.uv.shape) + [419.0, 986.0], track.d,
                  track.sig_uv, track.d_kind)
    assert not check_pitch(pf.fit, still, Setup(), 0.0)[0]
    pf.fit.traj.a = pf.fit.traj.a + [0.0, 0.0, 25.0]                 # rises like no baseball
    assert not check_pitch(pf.fit, track, Setup(), 0.0)[0]


def test_plausibility_rejects_a_ball_moving_away_from_the_plate():
    pitch, cam = fastball(), behind_plate_camera()
    track = _track_from_truth(pitch, cam)
    fit = fit_trajectory(track, cam, Setup())
    assert plausible(fit, track, Setup())[0]
    rev = Track(frame=track.frame, t=track.t, uv=track.uv[::-1].copy(), d=track.d[::-1].copy(), sig_uv=track.sig_uv,
                d_kind=track.d_kind)
    assert not plausible(fit_trajectory(rev, cam, Setup()), rev, Setup())[0]


def test_metric_conventions():
    assert clock_from_angle(0) == "12:00"
    assert clock_from_angle(45) == "1:30"
    assert clock_from_angle(-30) == "11:00"
    assert clock_from_angle(180) == "6:00"
    # a pitch that runs toward third base (-x) is arm-side for a right-hander, glove-side for a left-hander
    tr = Trajectory(0.0, np.array([0.0, 16.5, 1.8]), np.array([0.0, -40.0, -1.0]), np.array([-3.0, 7.0, -5.0]))
    r = pitch_metrics(tr, Setup(throws="R"), 0.0)
    l = pitch_metrics(tr, Setup(throws="L"), 0.0)
    assert r["hb_in"] < 0 and r["hb_arm_side_in"] > 0 and l["hb_arm_side_in"] < 0
    assert 0 < r["movement_tilt_deg"] < 90                 # up and to the pitcher's right: 12-3 o'clock
    t_plate = tr.time_at_y(17 * IN)
    assert tr.pos(t_plate)[1] == pytest.approx(17 * IN, abs=1e-6)


# ------------------------------------------------------------------------------------------ ball measurement
def _disc_frame(d_px, centre, shade_bottom=0.45, blur=0.8, size=(160, 120)):
    w, h = size
    bg = np.zeros((h, w, 3), np.uint8)
    bg[:] = (60, 120, 70)
    s = 8
    yy, xx = np.mgrid[0:h * s, 0:w * s].astype(np.float32)
    xx, yy = (xx + 0.5) / s, (yy + 0.5) / s
    r = np.hypot(xx - centre[0], yy - centre[1])
    inside = r <= d_px / 2
    lit = np.clip(1.0 - (yy - (centre[1] - d_px / 2)) / d_px * (1 - shade_bottom), shade_bottom, 1.0)
    img = np.empty((h * s, w * s, 3), np.float32)
    img[:] = (60, 120, 70)
    img[inside] = (np.array([225, 230, 235], np.float32)[None, :] * lit[inside, None])
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    img = cv2.GaussianBlur(img, (0, 0), blur)
    return np.clip(img, 0, 255).astype(np.uint8), bg


@pytest.mark.parametrize("d_px", [8.0, 14.0, 24.0])
def test_ball_edge_measurement(d_px):
    centre = (80.3, 60.7)
    frame, bg = _disc_frame(d_px, centre)
    m = measure_crop(crop_at(frame, bg, (centre[0] + 1.0, centre[1] - 0.8), d_px))
    assert m is not None and m.kind == KIND_MINOR
    assert m.d == pytest.approx(d_px, rel=0.08)
    assert np.hypot(m.u - centre[0], m.v - centre[1]) < 0.5


def test_ball_merged_with_a_larger_object_is_not_measured():
    frame, bg = _disc_frame(12.0, (80.0, 60.0))
    cv2.rectangle(frame, (60, 40), (150, 110), (230, 230, 230), -1)   # a jersey behind the ball
    assert measure_crop(crop_at(frame, bg, (80.0, 60.0), 12.0)) is None


def test_small_shaded_ball_is_centred():
    """7 px across, its underside lost against the grass: the outline alone reads it too high."""
    errs = []
    for k in range(6):
        centre = (80.0 + 0.17 * k, 60.0 + 0.15 * k)
        frame, bg = _disc_frame(7.0, centre, shade_bottom=0.5)
        c = crop_at(frame, bg, (centre[0] + 0.5, centre[1] - 0.6), 7.0)
        m = measure_crop(c)
        errs.append((abs(m.v - centre[1]), abs(refine_small(c, m).v - centre[1])))
    edge, disc = np.mean(errs, axis=0)
    assert disc < 0.35 and disc < edge


def test_a_ball_at_rest_in_the_glove_ends_the_track():
    flight = np.column_stack([np.full(30, 550.0), 930.0 + 1.3 * np.arange(30)])
    seen = flight + np.random.default_rng(0).normal(0, 0.2, flight.shape)
    assert _resting(seen, flight) == 0
    seen[22:] = [550.0, 960.0]                                         # it stays put while the flight would go on
    assert 7 <= _resting(seen, flight) <= 9


def test_ball_in_front_of_the_pitcher_is_measured():
    centre = (80.0, 60.0)
    frame, bg = _disc_frame(9.0, centre)
    ball = np.abs(frame.astype(int) - bg).max(axis=2) > 8
    body = np.full_like(frame, 105)
    body[ball] = frame[ball]
    c = crop_at(body, bg, (80.6, 59.5), 9.0)
    assert measure_crop(c) is None
    m = measure_crop(on_body(c))
    assert np.hypot(m.u - centre[0], m.v - centre[1]) < 0.7
    assert on_body(crop_at(frame, bg, centre, 9.0)) is None           # the empty field is not a body


# ------------------------------------------------------------------------------------------ spin
def _spin_patches(omega, n=12, radius=18.0, fps=240.0, seed=5):
    """Ball patches rendered orthographically (stitched texture, Lambert shading) for a camera looking
    straight at the ball, spinning at `omega` (world, rad/s)."""
    cam = look_at([0.0, -4.0, 1.0], [0.0, 10.0, 1.0], 60.0, (1280, 720))
    tex = BallTexture(b=0.27)
    R0 = Rotation.random(random_state=seed)
    half = int(np.ceil(1.25 * radius))
    size = 2 * half + 1
    V = cam.R.T                                    # patch frame -> world (ball on the optical axis)
    light = np.array([-0.3, -1.0, 1.2])
    light /= np.linalg.norm(light)
    patches = {}
    ss = 3
    for k in range(n):
        t = k / fps
        Rwb = Rotation.from_rotvec(np.asarray(omega) * t) * R0
        g = (np.arange(size * ss) + 0.5) / ss
        X, Y = np.meshgrid(g, g)
        x, y = (X - (half + 0.5)) / radius, (Y - (half + 0.5)) / radius
        r2 = x * x + y * y
        inside = r2 < 1.0
        n_p = np.stack([x, y, -np.sqrt(np.clip(1 - r2, 0, 1))], axis=-1)[inside]
        n_w = n_p @ V.T
        col = tex.colour(Rwb.inv().apply(n_w)) * (0.45 + 0.6 * np.clip(n_w @ light, 0, None))[:, None] * 255
        img = np.zeros((size * ss, size * ss, 3), np.float32)
        img[:] = (60, 120, 70)
        img[inside] = col
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        img = np.clip(img + np.random.default_rng(k).normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)
        patches[k] = {"img": img, "bg": np.full_like(img, (60, 120, 70)), "center": (half + 0.5, half + 0.5),
                      "radius": radius, "t": t, "uv": (cam.cx, cam.cy), "elongation": 1.0}
    traj = Trajectory(0.0, np.array([0.0, 0.0, 1.0]), np.array([0.0, -40.0, 0.0]), np.zeros(3))
    return patches, cam, traj


@pytest.mark.parametrize("rpm,axis", [(2300, [-1.0, -0.2, -0.4]), (2700, [1.0, 0.3, -0.5])])
def test_spin_from_seams(rpm, axis):
    axis = np.asarray(axis) / np.linalg.norm(axis)
    omega = rpm * 2 * np.pi / 60 * axis
    patches, cam, traj = _spin_patches(omega)
    sr = estimate_spin(patches, cam, traj, 240.0)
    assert sr.ok, sr.reason
    assert sr.rpm == pytest.approx(rpm, rel=0.03)
    assert np.degrees(np.arccos(np.clip(np.dot(sr.axis_world, axis), -1, 1))) < 10
    assert sr.confidence in ("high", "medium")


def test_spin_needs_slow_motion_and_a_large_ball():
    patches, cam, traj = _spin_patches(2300 * 2 * np.pi / 60 * np.array([-1.0, 0.0, 0.0]), n=8)
    assert not estimate_spin(patches, cam, traj, 120.0).ok
    small = {k: dict(p, radius=5.0) for k, p in patches.items()}
    assert not estimate_spin(small, cam, traj, 240.0).ok


# ------------------------------------------------------------------------------------------ analysis folder
def test_marking_page_values_reach_the_analysis():
    o = FlightOptions(distance_ft=60.5, catch_ft=3.0).validate()
    s = o.calibrated_setup({"distance_ft": 54.0, "mound_in": 8.0, "catcher": "none", "catch_ft": None})
    assert (s.distance_ft, s.mound_in, s.catcher, s.catch_ft) == (54.0, 8.0, False, None)
    s = o.calibrated_setup({"distance_ft": 54.0, "mound_in": 8.0})           # marked before the field existed
    assert s.catcher and s.catch_ft == 3.0
    for bad in (dict(catcher="maybe"), dict(catch_ft=50.0)):
        with pytest.raises(ValueError):
            FlightOptions(**bad).validate()


def test_times_of_a_clip_with_uneven_frames():
    """1 s at 30 fps, 1 s at 240, 0.5 s at 30: the average rate (114 fps) puts frame 150 184 ms too early."""
    t = np.concatenate([np.arange(30) / 30, 1 + np.arange(240) / 240, 2 + np.arange(15) / 30])
    times = np.arange(len(t)), t
    assert pipeline._fps(times) == pytest.approx(240, rel=0.01)
    assert pipeline._frame_at(times, 1.5) == 150


def test_an_interrupted_analysis_is_queued_again_in_its_phase(tmp_path):
    class Queue:
        def __init__(self):
            self.ran = []

        def submit(self, fn, *args):
            self.ran.append(args)

    jobs = FlightJobs(tmp_path, Queue())
    fid, d = jobs.create("a.mp4", ".mp4", FlightOptions().validate())
    (d / "input.mp4").write_bytes(b"clip")
    jobs._write_meta(fid, size_bytes=4, status="running", phase="analyze")
    write_json(d / "calibration.json", {"plate_px": [[1.0, 2.0]]})
    jobs.recover()
    m = jobs.meta(fid)
    assert m["status"] == "queued" and m["phase"] == "analyze" and m["restarts"] == 1
    assert jobs._worker.ran == [(fid,)] and (d / "calibration.json").exists()
    jobs._write_meta(fid, status="done", summary={"release_speed_mph": 90.0})
    jobs.submit(fid, "analyze")                                     # a re-run shows no numbers until it has its own
    assert jobs.meta(fid)["summary"] is None and jobs.meta(fid)["restarts"] == 0


@pytest.fixture(scope="module")
def mound_clip(tmp_path_factory):
    """A pitch filmed as the app recommends, from just behind the pitcher, who is in the picture from the first frame
    to the last, so that he is part of the background. 120 fps; the middle of a 1080p picture, to save time."""
    full = pitchlab_camera()
    cam = Camera(f=full.f, cx=360.0, cy=640.0, rvec=full.rvec, tvec=full.tvec, width=720, height=1280)
    d = tmp_path_factory.mktemp("mound")
    truth = render_clip(d / "input.mp4", Scene(cam=cam, pitch=fastball(), fps=120.0, catch_y=-2 * FT, blur_px=0.5, seed=4,
                                               t_start=-0.05, t_end=0.5, exposure_s=1 / 1000))
    return d / "input.mp4", truth


def _analyze(d, clip, truth, **opts):
    (d / "input.mp4").write_bytes(clip.read_bytes())
    o = FlightOptions(**opts).validate()
    meta = {"options": pipeline.options_dict(o), "input_file": "input.mp4"}
    meta |= pipeline.prepare(d, o, d / "input.mp4", lambda f, s: None)
    rng = np.random.default_rng(5)
    body = {"plate_px": (truth.plate_px + rng.normal(0, 0.7, (5, 2))).tolist(), "distance_ft": 60.5, "mound_in": 10,
            **_tape(truth.scene.cam, rng, (0.08, 0.15))}
    rec = pipeline.calibrate_flight(d, meta, body)
    assert rec["view"] == "release" and rec["refinement"]["used"]
    return meta, pipeline.analyze(d, meta)


def _check_fastball(res, truth, speed, brk, ext):
    p, mt = res["pitch"], true_metrics(truth.scene.pitch)
    assert p["release_speed_mph"] == pytest.approx(90.0, abs=speed)
    assert p["ivb_in"] == pytest.approx(mt["ivb_in"], abs=brk)
    assert p["hb_in"] == pytest.approx(mt["hb_in"], abs=brk)
    assert p["plate_x_in"] == pytest.approx(mt["plate_x_in"], abs=1.5)
    assert p["plate_z_in"] == pytest.approx(mt["plate_z_in"], abs=4.0)
    assert p["extension_ft"] == pytest.approx(mt["extension_ft"], abs=ext)
    assert res["release"]["observed"] and res["catch"]["used"]
    assert abs(p["release_speed_mph"] - 90.0) < 3 * res["uncertainty"]["release_speed_mph"]


def test_filmed_from_behind_the_pitcher(mound_clip, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "_render", lambda *a, **k: None)          # the tracer video is tested with the API
    clip, truth = mound_clip
    # uploaded with the wrong distance, put right on the marking page
    meta, res = _analyze(tmp_path, clip, truth, distance_ft=54.0)
    assert res["setup"]["distance_ft"] == 60.5
    _check_fastball(res, truth, speed=2.5, brk=2.5, ext=1.3)
    assert abs(res["release"]["frame"] - truth.release_frame) <= 1.5
    # marks changed afterwards do not touch the result until the clip is analysed again
    rec = read_json(tmp_path / "calibration.json")
    assert not pipeline.calibration_changed(tmp_path)
    write_json(tmp_path / "calibration.json", rec | {"camera_ahead_ft": rec["camera_ahead_ft"] + 3.0})
    assert pipeline.calibration_changed(tmp_path)
    again = pipeline.recompute_release(tmp_path, meta, None)
    assert again["pitch"]["release_speed_mph"] == pytest.approx(res["pitch"]["release_speed_mph"], abs=0.3)
    # a click on a wind-up frame is refused and changes nothing
    with pytest.raises(ValueError, match="does not fit a release"):
        pipeline.recompute_release(tmp_path, meta, 0)
    assert read_json(tmp_path / "result.json")["release"]["source"] == "auto"


def test_filmed_from_behind_the_pitcher_at_60_fps(mound_clip, tmp_path, monkeypatch):
    """Every other frame of the same clip."""
    clip, truth = mound_clip
    half = tmp_path / "half.mp4"
    with H264Writer(half, (720, 1280), 60.0) as w:
        for i, _, frame in pipeline.frame_times(clip, None, None, None):
            if i % 2 == 0:
                w.write(frame)
    monkeypatch.setattr(pipeline, "_render", lambda *a, **k: None)
    detections = []
    detect = pipeline.detect
    monkeypatch.setattr(pipeline, "detect", lambda *a, **k: detections or detections.extend(detect(*a, **k)) or detections)
    meta, res = _analyze(tmp_path, half, truth)
    _check_fastball(res, truth, speed=4.0, brk=4.0, ext=1.8)
    assert any("60 fps" in w for w in res["quality"]["warnings"])
    # and when nothing in the clip can be a pitch, the message says what the frame rate has to do with it
    with monkeypatch.context() as m:
        m.setattr(pipeline, "pitch_tracks", lambda *a: iter(()))
        with pytest.raises(FlightError, match="60 fps"):
            pipeline.analyze(tmp_path, meta)
    # an impossible flight is never a finished result
    monkeypatch.setattr(pipeline, "MAX_ATTEMPTS", 1)
    monkeypatch.setattr(pipeline, "check_pitch", lambda *a: (False, "speed 0 mph"))
    with pytest.raises(FlightError, match="not a possible pitch"):
        pipeline.analyze(tmp_path, meta)


# ------------------------------------------------------------------------------------------ API
@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from pitchlab.server import app
    with TestClient(app) as c:
        yield c


def test_flight_api_validation(client, tmp_path):
    assert client.get("/api/flights").status_code == 200
    assert client.get("/api/flights/0123456789ab").status_code == 404
    assert client.get("/api/flights/..%2F..%2Fetc").status_code == 404
    assert client.post("/api/flights", files={"file": ("notes.txt", b"x", "text/plain")}).status_code == 415
    assert client.post("/api/flights", files={"file": ("a.mp4", b"", "video/mp4")}).status_code == 422
    assert client.post("/api/flights", files={"file": ("a.mp4", b"x", "video/mp4")}, data={"throws": "X"}).status_code == 422
    assert client.post("/api/flights", files={"file": ("a.mp4", b"x", "video/mp4")}, data={"distance_ft": "abc"}).status_code == 422
    assert client.post("/api/flights", files={"file": ("a.mp4", b"x", "video/mp4")}, data={"catcher": "maybe"}).status_code == 422
    assert client.post("/api/flights", files={"file": ("a.mp4", b"x", "video/mp4")}, data={"catch_ft": "99"}).status_code == 422
    assert client.post("/api/flights", files={"file": ("a.mp4", b"x", "video/mp4")}, data={"zone_bottom_in": "40", "zone_top_in": "42"}).status_code == 422


def _wait(client, fid, statuses, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        m = client.get(f"/api/flights/{fid}").json()["meta"]
        if m["status"] in statuses:
            return m
        time.sleep(0.5)
    raise AssertionError(f"flight {fid} did not reach {statuses}")


def test_flight_end_to_end(client, tmp_path, monkeypatch):
    """Upload a synthetic fastball filmed at the release (PitchLab's set-up), mark the plate on an empty
    frame with the camera's taped position, analyze, override the release, and read the results back."""
    monkeypatch.setattr("pitchlab.flight.spin.MAX_FRAMES", 12)               # 20 in the app; half the time here
    cam = release_camera((1280, 720))
    clip = tmp_path / "pitch.mp4"
    truth = render_clip(clip, Scene(cam=cam, pitch=fastball(), lead_empty_s=0.05, t_start=-0.08))
    r = client.post("/api/flights", files={"file": ("pitch.mp4", clip.read_bytes(), "video/mp4")},
                    data={"throws": "R", "label": "synthetic"})
    assert r.status_code == 202
    fid = r.json()["id"]
    assert client.post(f"/api/flights/{fid}/analyze").status_code in (409,)      # not prepared / not marked yet
    meta = _wait(client, fid, ("calibrate", "failed"))
    assert meta["status"] == "calibrate", meta.get("error")
    assert client.get(f"/api/flights/{fid}/background.jpg").status_code == 200
    assert client.get(f"/api/flights/{fid}/frames/0.jpg").status_code == 200
    assert client.post(f"/api/flights/{fid}/analyze").status_code == 409          # no calibration yet
    assert client.post(f"/api/flights/{fid}/calibration", json={"plate_px": [[1, 2]], "image": 0}).status_code == 422
    rng = np.random.default_rng(1)
    plate = truth.plate_px + rng.normal(0, 0.8, (5, 2))
    r = client.post(f"/api/flights/{fid}/calibration", json={"plate_px": plate.tolist(), "image": 0})
    assert r.status_code == 422                                               # rubber out of frame, no tape
    r = client.post(f"/api/flights/{fid}/calibration", json={"plate_px": plate.tolist(), "image": 0, **_tape(cam, rng, (0.1, 0.2))})
    assert r.status_code == 200, r.text
    cal = r.json()
    assert cal["view"] == "release" and cal["overlay"]["zone"] is not None
    assert np.linalg.norm(np.array(cal["camera_position_ft"]) * FT - cam.center) < 0.5   # plate ~25 px wide at 720p
    assert client.post(f"/api/flights/{fid}/analyze").status_code == 202
    meta = _wait(client, fid, ("done", "failed"))
    assert meta["status"] == "done", meta.get("error")
    res = client.get(f"/api/flights/{fid}").json()["result"]
    p = res["pitch"]
    v_true = np.linalg.norm(truth.scene.pitch.vel[0]) / MPH
    assert res["release"]["observed"]                                          # the ball is seen leaving the hand
    assert p["release_speed_mph"] == pytest.approx(v_true, abs=3.0)
    assert res["uncertainty"]["release_speed_mph"] > 0
    assert p["strike"] is True
    assert res["spin"]["ok"] and res["spin"]["rpm"] == pytest.approx(2300, rel=0.05)
    assert client.get(f"/api/flights/{fid}/tracer.mp4").status_code == 200
    assert client.get(f"/api/flights/{fid}/seams.jpg").status_code == 200
    # the release frame picked by hand anchors the speed
    r = client.post(f"/api/flights/{fid}/release", json={"frame": int(round(truth.release_frame))})
    assert r.status_code == 200, r.text
    out = r.json()["result"]
    assert out["release"]["source"] == "manual"
    assert out["pitch"]["release_speed_mph"] == pytest.approx(v_true, abs=2.5)
    assert out["spin"]["rpm"] == res["spin"]["rpm"]
    assert client.post(f"/api/flights/{fid}/release", json={"frame": 5}).status_code == 422       # a wind-up frame
    assert client.get(f"/api/flights/{fid}").json()["result"]["release"]["source"] == "manual"
    detail = client.get(f"/api/flights/{fid}").json()
    assert detail["outdated"] is False and detail["marks_changed"] is False
    summary = r.json()["meta"]["summary"]
    assert summary["spin_rpm"] and summary["release_seen"]
    assert client.post(f"/api/flights/{fid}/release", json={"frame": 10_000}).status_code == 422
    # copying the marks onto another clip reuses the camera
    assert client.post(f"/api/flights/{fid}/calibration", json={"copy_from": "0123456789ab"}).status_code == 404
    assert client.delete(f"/api/flights/{fid}").status_code == 204
    assert client.get(f"/api/flights/{fid}").status_code == 404
