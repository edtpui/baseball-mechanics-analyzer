"""Driveline swings rendered through a virtual camera must come out of the video preprocessing with the same
metrics as the lab data: this checks camera->lab rotation, batting-side detection and mirroring, view
detection, image-space foot plant and contact, and the stride / forward-move tracks."""
import numpy as np
import pytest

from conftest import needs_swing_driveline as needs_driveline, needs_swing_reference as needs_reference
from pitchlab.motion_prior import load_prior
from pitchlab.swing.config import REFERENCE_DIR
from pitchlab.swing.driveline import simulate_video
from pitchlab.swing.events import calib_for_view, detect_events
from pitchlab.swing.kinematics import kinematics
from pitchlab.swing.metrics import STARTS_LATE, compute_metrics
from pitchlab.swing.preprocess import prepare
from pitchlab.tracking import PRIOR_FILE
from swing_synthetic import add_noise, blur_hands, driveline_track


# the hitting data and reference under the pitching tests' fixture names
@pytest.fixture(scope="session")
def trials(swing_trials):
    return swing_trials


@pytest.fixture(scope="session")
def reference(swing_reference):
    return swing_reference

pytestmark = [needs_driveline, needs_reference]

HEADING_FREE = ["max_lead_knee_flexion", "lead_knee_flexion_fp", "lead_knee_flexion_contact", "hip_shoulder_sep_fp",
                "max_hip_shoulder_sep", "trunk_flexion_load", "max_trunk_lateral", "rear_elbow_flexion_fp",
                "rear_shoulder_abduction_fp", "lead_elbow_flexion_contact"]
HEADING = ["stride_angle", "pelvis_rotation_load", "torso_rotation_load", "pelvis_rotation_fp", "torso_rotation_fp",
           "pelvis_rotation_contact"]
TOL_DEG = 4.0


def pick(trials, bats, n=2):
    good = [t for t in trials if t.bats == bats and np.isfinite(t.events_s["fp"])
            and 0.08 < t.events_s["contact"] - t.events_s["fp"] < 0.16 and t.events_s["fp"] - t.t[0] > 0.8]
    return good[:n]


def metrics_of(m, reference, view, height_m):
    kin = kinematics(m)
    ev = detect_events(m.t, kin, calib_for_view(reference.calibration, view))
    met = compute_metrics(m, kin, ev, reference.height_per_leg_length, height_m, reference.height_per_leg_length_3d)
    return met, ev


def lab_metrics(tr, reference, fps=240.0, view="side"):
    m = simulate_video(tr, fps, 0.0, np.random.default_rng(0), view=view, camera="nominal",
                       prior=load_prior(REFERENCE_DIR / PRIOR_FILE))
    met, ev = metrics_of(m, reference, view, tr.height_m)
    return met, ev, m


@pytest.mark.parametrize("bats", ["R", "L"])
def test_side_view_matches_lab(trials, reference, bats):
    for tr in pick(trials, bats):
        lab, lab_ev, lab_m = lab_metrics(tr, reference)
        prep = prepare(driveline_track(tr, "side"), "auto", "square", None, reference.calibration)
        assert prep.bats == bats
        assert prep.camera_view == "side"
        vid, ev = metrics_of(prep.motion, reference, prep.camera_view, tr.height_m)
        assert abs(prep.motion.t[ev.contact] - lab_m.t[lab_ev.contact]) <= 2.5 / 240
        assert abs(prep.motion.t[ev.fp] - lab_m.t[lab_ev.fp]) <= 0.02
        assert ev.load is not None and abs(prep.motion.t[ev.load] - lab_m.t[lab_ev.load]) <= 0.03
        for k in HEADING_FREE + HEADING:
            assert vid[k] == pytest.approx(lab[k], abs=TOL_DEG), (tr.session_swing, k, vid[k], lab[k])
        assert vid["max_pelvis_rot_velo"] == pytest.approx(lab["max_pelvis_rot_velo"], abs=30)
        assert vid["max_lead_arm_speed"] == pytest.approx(lab["max_lead_arm_speed"], abs=60)
        assert vid["max_hand_speed"] == pytest.approx(lab["max_hand_speed"], abs=1.0)
        assert vid["stride_length"] == pytest.approx(lab["stride_length"], abs=5.0)
        assert vid["max_pelvis_fwd_velo"] is not None


@pytest.mark.parametrize("bats", ["R", "L"])
def test_behind_view_drops_translation_metrics(trials, reference, bats):
    tr = pick(trials, bats, 1)[0]
    lab, _, _ = lab_metrics(tr, reference, view="behind")
    prep = prepare(driveline_track(tr, "behind"), "auto", "square", None, reference.calibration)
    assert prep.camera_view == "behind"
    assert prep.bats == bats
    assert prep.motion.track_forward is None
    vid, _ = metrics_of(prep.motion, reference, prep.camera_view, tr.height_m)
    assert vid["stride_length"] is None and vid["max_pelvis_fwd_velo"] is None
    for k in ["hip_shoulder_sep_fp", "max_trunk_lateral", "rear_elbow_flexion_fp", "lead_knee_flexion_contact"]:
        assert vid[k] == pytest.approx(lab[k], abs=TOL_DEG + 2.0), (k, vid[k], lab[k])


def test_angled_camera_hides_heading_metrics(trials, reference):
    tr = pick(trials, "R", 1)[0]
    prep = prepare(driveline_track(tr, "side"), "auto", "angled", None, reference.calibration)
    vid, _ = metrics_of(prep.motion, reference, prep.camera_view, tr.height_m)
    assert all(vid[k] is None for k in HEADING)
    assert vid["hip_shoulder_sep_fp"] is not None and vid["max_hip_shoulder_sep"] is not None


def test_wrong_batting_side_is_overridden_by_body_rotation(trials, reference):
    tr = pick(trials, "R", 1)[0]
    prep = prepare(driveline_track(tr, "side"), "L", "square", None, reference.calibration)
    assert prep.bats == "R"
    assert any("turns like" in n for n in prep.notes)
    assert prep.quality["batting_side_turn_deg"] > 60


def test_capture_fps_override_rescales_time(trials, reference):
    tr = pick(trials, "R", 1)[0]
    track = driveline_track(tr, "side", fps=240.0)
    track.t = np.arange(len(track.t)) / 30.0          # slow-motion export: 240 fps footage played at 30 fps
    slow = prepare(track, "auto", "square", None, reference.calibration)
    fixed = prepare(track, "auto", "square", 240.0, reference.calibration)
    assert slow.quality["fps_effective"] == pytest.approx(30.0)
    assert fixed.quality["fps_effective"] == pytest.approx(240.0)


def test_depth_jumps_on_the_hands_do_not_move_contact(trials, reference):
    """MediaPipe's depth for fast-moving hands jumps between frames; contact is timed from the image."""
    tr = pick(trials, "R", 1)[0]
    clean = prepare(driveline_track(tr, "side"), "auto", "square", None, reference.calibration)
    ct_clean = detect_events(clean.motion.t, kinematics(clean.motion), calib_for_view(reference.calibration, "side")).contact
    track = driveline_track(tr, "side")
    rng = np.random.default_rng(1)
    for k in range(ct_clean - 60, ct_clean - 5, 4):           # spikes through the swing, alternate signs
        track.world[k, [15, 16], 2] += 0.4 * (1 if rng.random() > 0.5 else -1)
    noisy = prepare(track, "auto", "square", None, reference.calibration)
    ct_noisy = detect_events(noisy.motion.t, kinematics(noisy.motion), calib_for_view(reference.calibration, "side")).contact
    assert abs(ct_noisy - ct_clean) <= 1


def contact_error(track, tr, reference, alignment="square"):
    prep = prepare(track, tr.bats, alignment, None, reference.calibration)
    ev = detect_events(prep.motion.t, kinematics(prep.motion), calib_for_view(reference.calibration, prep.camera_view))
    return prep.motion.t[ev.contact] + track.t[0] - tr.events_s["contact"], ev, prep


@pytest.mark.parametrize("fps", [30.0, 60.0])
def test_contact_survives_blurred_hands(trials, reference, fps):
    """Hands lost from 100 ms before contact to 40 ms after: contact used to land 170-190 ms late, unmarked."""
    errs = []
    hitters = {}                 # one swing each: one hitter's habits must not decide the median
    for tr in pick(trials, "R", 40) + pick(trials, "L", 40):
        hitters.setdefault((tr.bats, tr.user), tr)
    chosen = [tr for (bats, _), tr in hitters.items() if bats == "R"][:4] + [tr for (bats, _), tr in hitters.items() if bats == "L"][:3]
    assert len(chosen) == 7
    for i, tr in enumerate(chosen):
        ct = tr.events_s["contact"]
        rng = np.random.default_rng(i)
        track = blur_hands(add_noise(driveline_track(tr, "side", fps=fps), rng), ct - 0.10, ct + 0.04, rng)
        err, ev, prep = contact_error(track, tr, reference)
        errs.append(abs(err))
        assert ev.source["contact"] == "estimated"
        assert not kinematics(prep.motion)["hands_valid"][ev.contact]          # reconstructed, never "tracked"
    assert np.median(errs) < 0.020 and max(errs) < 0.045


@pytest.mark.parametrize("yaw", [30.0, -30.0])
def test_contact_from_an_angle(trials, reference, yaw):
    errs = [contact_error(driveline_track(tr, "side", fps=120.0, yaw_deg=yaw), tr, reference, "angled")[0]
            for tr in pick(trials, "R", 3) + pick(trials, "L", 2)]
    assert np.median(np.abs(errs)) < 0.012 and np.abs(errs).max() < 0.03


@pytest.mark.parametrize("bats", ["R", "L"])
def test_camera_off_square_is_measured(trials, reference, bats):
    for tr in pick(trials, bats, 3):
        square = prepare(driveline_track(tr, "side", fps=120.0), bats, "square", None, reference.calibration)
        assert square.heading_known and not square.quality["heading_measured"]
        off = prepare(driveline_track(tr, "side", fps=120.0, yaw_deg=35.0), bats, "square", None, reference.calibration)
        assert not off.heading_known and off.camera_view == "side"
        assert off.quality["camera_off_square_deg"] == pytest.approx(35.0, abs=12.0)
        assert any("off square" in n for n in off.notes)


def test_slightly_off_square_rotation_is_corrected(trials, reference):
    fixed = []
    for tr in pick(trials, "R", 4) + pick(trials, "L", 4):
        lab = lab_metrics(tr, reference)[0]["pelvis_rotation_contact"]
        prep = prepare(driveline_track(tr, "side", fps=120.0, yaw_deg=17.0), tr.bats, "square", None, reference.calibration)
        if prep.quality["heading_measured"]:
            fixed.append(abs(metrics_of(prep.motion, reference, "side", tr.height_m)[0]["pelvis_rotation_contact"] - lab))
    assert len(fixed) >= 3 and np.median(fixed) < 9.0           # 17 deg without the correction


def test_batting_side_from_behind_at_high_frame_rate(trials, reference):
    """Jitter differentiated at 240 fps used to outrun the hands and pick the wrong swing time and side."""
    for i, tr in enumerate(pick(trials, "R", 4) + pick(trials, "L", 4)):
        track = add_noise(driveline_track(tr, "behind"), np.random.default_rng(i), 1.5)
        assert prepare(track, "auto", "square", None, reference.calibration).bats == tr.bats


def test_scale_does_not_depend_on_the_length_of_the_stance(trials, reference):
    tr = pick(trials, "R", 1)[0]
    track = driveline_track(tr, "side", fps=120.0)
    prep = prepare(track, "R", "square", None, reference.calibration)
    still = np.zeros(6 * 120, dtype=int)                       # hold the first frame for 6 s
    order = np.concatenate([still, np.arange(len(track.t))])
    for name in ("image", "world", "visibility", "detected"):
        setattr(track, name, getattr(track, name)[order])
    track.t = np.arange(len(order)) / 120.0
    track.frame_index = np.arange(len(order))
    long = prepare(track, "R", "square", None, reference.calibration)
    assert long.motion.track_scale == pytest.approx(prep.motion.track_scale, rel=0.003)


def test_late_clip_start_withholds_the_knee_bend(trials, reference):
    tr = pick(trials, "R", 1)[0]
    track = driveline_track(tr, "side", fps=120.0)
    keep = track.t >= tr.events_s["contact"] - 0.35
    for name in ("t", "frame_index", "image", "world", "visibility", "detected"):
        setattr(track, name, getattr(track, name)[keep])
    prep = prepare(track, "R", "square", None, reference.calibration)
    kin = kinematics(prep.motion)
    reasons = {}
    ev = detect_events(prep.motion.t, kin, calib_for_view(reference.calibration, "side"))
    met = compute_metrics(prep.motion, kin, ev, reasons=reasons)
    assert met["max_lead_knee_flexion"] is None and reasons["max_lead_knee_flexion"] == STARTS_LATE
    assert met["pelvis_rotation_contact"] is not None
