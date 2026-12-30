"""Recovering lost and misplaced body parts: the motion prior, the choice between pose passes, and what the rest
of the analysis does with positions that were reconstructed instead of seen. Driveline pitches through a virtual
camera give the true positions."""
import numpy as np
import pytest

from conftest import needs_driveline, needs_reference
from pitchlab import tracking
from pitchlab.config import REFERENCE_DIR
from pitchlab.events import Events, calib_for_view, detect_events
from pitchlab.kinematics import kinematics
from pitchlab.metrics import normalise_rotation
from pitchlab.motion_prior import load_prior, off_arm_side
from pitchlab.pose import PoseTrack
from pitchlab.preprocess import prepare, repair_swaps
from pitchlab.reference import Reference
from pitchlab.signals import lowpass
from pitchlab.skeleton import mediapipe_indices
from synthetic import driveline_track

needs_prior = pytest.mark.skipif(not (REFERENCE_DIR / tracking.PRIOR_FILE).exists(), reason="motion prior not built")


def pitch(trials, throws="R", n=0):
    return [t for t in trials if t.throws == throws and np.isfinite(t.events_s["fp"])
            and 0.1 < t.events_s["br"] - t.events_s["fp"] < 0.2][n]


def blur_arm(track, tr, before=0.035, after=0.12, seed=0):
    """What a 60 fps clip does to the arm: half the frames around release have no usable position, the other half
    put the throwing hand on the glove hand with high confidence."""
    rng = np.random.default_rng(seed)
    e, w, ge, gw = (14, 16, 13, 15) if tr.throws == "R" else (13, 15, 14, 16)
    lost = np.flatnonzero((track.t >= tr.events_s["br"] - before) & (track.t <= tr.events_s["br"] + after))
    for k, f in enumerate(lost):
        if k % 2:
            track.visibility[f, [e, w]] = 0.1
            track.image[f, [e, w]] += rng.normal(0, 60, (2, 2))
        else:
            track.visibility[f, [e, w]] = 0.95
            track.image[f, [e, w]] = track.image[f, [ge, gw]] + rng.normal(0, 5, (2, 2))
            track.world[f, [e, w]] = track.world[f, [ge, gw]]
    return lost


def stand_first(track, seconds, fps):
    """Prepend a pitcher standing in clear view."""
    n = int(seconds * fps)
    for name in ("image", "world", "visibility", "detected"):
        a = getattr(track, name)
        setattr(track, name, np.concatenate([np.repeat(a[:1], n, axis=0), a]))
    track.t = np.arange(len(track.image)) / fps
    track.frame_index = np.arange(len(track.t))
    return n


@needs_driveline
@needs_reference
@needs_prior
@pytest.mark.parametrize("throws,view", [("R", "side"), ("L", "side"), ("R", "behind")])
def test_blurred_arm_is_put_back_where_it_was(trials, reference, throws, view):
    tr = pitch(trials, throws)
    truth = driveline_track(tr, view, fps=60.0)
    track = driveline_track(tr, view, fps=60.0)
    lost = blur_arm(track, tr)
    prep = prepare(track, "auto", "square", None, reference.calibration)
    wrist = 16 if throws == "R" else 15
    err = np.linalg.norm(prep.image_smooth[lost, wrist] - truth.image[lost, wrist], axis=1) / prep.quality["leg_length_px"]
    assert prep.throws == throws
    assert np.isfinite(err).all() and np.median(err) < 0.15, err
    # a hand that sat on the glove with 0.95 confidence is only taken for a measurement if the throwing hand is there
    assert (err[prep.measured[lost, wrist]] < 0.3).all() and prep.measured[lost, wrist].mean() < 0.3
    assert prep.quality["tracking"]["reconstructed_frames"]["throwing arm"] >= 5

    ev = detect_events(prep.motion.t, kinematics(prep.motion), calib_for_view(reference.calibration, prep.camera_view))
    assert abs(prep.motion.t[ev.br] - (tr.events_s["br"] - tr.t[0])) <= 0.025
    assert ev.source["br"] == "estimated" and any("too blurred to see at release" in n for n in ev.notes)


@needs_driveline
@needs_reference
@needs_prior
def test_a_long_clear_windup_does_not_hide_the_blurred_pitch(trials, reference):
    """A real night clip: the pitcher stands in clear view for 1.5 s, then the delivery blurs. Standing still is
    easy to explain, and the search for the pitch used to settle there (release 1.4 s early)."""
    tr = pitch(trials, "R", 1)
    track = driveline_track(tr, "side", fps=60.0)
    blur_arm(track, tr)
    n = stand_first(track, 2.5, 60.0)
    prep = prepare(track, "auto", "square", None, reference.calibration)
    ev = detect_events(prep.motion.t, kinematics(prep.motion), calib_for_view(reference.calibration, prep.camera_view))
    assert prep.throws == "R"
    assert abs(prep.motion.t[ev.br] - (tr.events_s["br"] - tr.t[0] + n / 60.0)) <= 0.035


@needs_driveline
@needs_reference
@needs_prior
def test_clean_clip_is_left_alone(trials, reference):
    track = driveline_track(pitch(trials), "side", fps=240.0)
    prep = prepare(track, "auto", "square", None, reference.calibration)
    assert prep.measured[:, mediapipe_indices("R")].all()
    assert set(prep.quality["tracking"]["reconstructed_frames"].values()) == {0}
    off = np.linalg.norm(prep.image_smooth[20:-20, 16] - track.image[20:-20, 16], axis=1)
    assert np.percentile(off, 95) < 0.03 * prep.quality["leg_length_px"]


@needs_driveline
@needs_prior
def test_a_better_pass_is_used_where_the_first_one_fails(trials):
    tr = pitch(trials)
    good = driveline_track(tr, "side", fps=60.0)
    bad = driveline_track(tr, "side", fps=60.0)
    f = np.flatnonzero(np.abs(bad.t - tr.events_s["br"]) < 0.06)
    centre = bad.image[f][:, [23, 24]].mean(axis=1, keepdims=True)
    bad.image[f] = centre + 0.15 * (bad.image[f] - centre)          # the skeleton folds up on the hips
    prior = load_prior(REFERENCE_DIR / tracking.PRIOR_FILE)
    t = bad.t - bad.t[0]
    passes = [(p.image, p.world, p.visibility) for p in (bad, good)]
    rec = tracking.reconstruct(prior, t, passes, mediapipe_indices("R"), mediapipe_indices("L"), False)
    core = [16, 26, 28, 25, 27]
    assert np.abs(rec.image[f][:, core] - good.image[f][:, core]).max() < 1.0
    assert rec.measured[f][:, core].all()


@needs_driveline
@needs_prior
def test_someone_who_is_not_pitching_is_not_fitted(trials):
    track = driveline_track(pitch(trials), "side", fps=60.0)
    rng = np.random.default_rng(0)
    for name, sd in (("image", 3.0), ("world", 0.01)):
        a = getattr(track, name)
        a[:] = a[:1] + rng.normal(0, sd, a.shape)                   # standing still for the whole clip
    prior = load_prior(REFERENCE_DIR / tracking.PRIOR_FILE)
    assert tracking.reconstruct(prior, track.t - track.t[0], [(track.image, track.world, track.visibility)],
                                mediapipe_indices("R"), mediapipe_indices("L"), False) is None


@needs_driveline
def test_badly_tracked_frames(trials):
    track = driveline_track(pitch(trials), "side", fps=60.0)
    assert not tracking.badly_tracked(track).any()
    centre = track.image[30, [23, 24]].mean(axis=0)
    track.image[30] = centre + 0.2 * (track.image[30] - centre)
    track.detected[40] = False
    track.visibility[50, [13, 14, 15, 16]] = 0.2
    assert np.flatnonzero(tracking.badly_tracked(track))[[0, -1]].tolist() == [30, 50]
    assert tracking.badly_tracked(track)[40]


def test_extra_passes_survive_saving(tmp_path):
    def track(v):
        return PoseTrack(t=np.arange(5) / 60, frame_index=np.arange(5), image=np.full((5, 33, 2), v), visibility=np.ones((5, 33)),
                         world=np.zeros((5, 33, 3)), detected=np.ones(5, bool), width=10, height=20)
    a = track(1.0)
    a.extra = [track(2.0), track(3.0)]
    a.save(tmp_path / "pose.npz")
    b = PoseTrack.load(tmp_path / "pose.npz")
    assert [e.image[0, 0, 0] for e in b.extra] == [2.0, 3.0] and b.extra[0].width == 10
    a.extra = []
    a.save(tmp_path / "pose.npz")
    assert PoseTrack.load(tmp_path / "pose.npz").extra == []


def test_arm_side_depends_on_the_hand():
    assert off_arm_side(0.0, False) == 0.0 and off_arm_side(-176.0, True) == pytest.approx(4.0)
    assert off_arm_side(180.0, False) == 180.0 and off_arm_side(90.0, True) == 90.0


def test_mirrored_body_takes_its_shoulders_along():
    """Exchanging the hips back but not the shoulders put them 180 degrees apart: a real clip showed 118 degrees of
    hip-shoulder separation, praised as a strength."""
    image = np.zeros((12, 33, 2))
    for i, x in ((11, 40), (12, 0), (23, 30), (24, 8), (25, 34), (26, 4), (27, 38), (28, 0), (29, 38), (30, 0), (31, 44), (32, 6)):
        image[:, i] = (x, 10 * i)
    world, vis = np.zeros((12, 33, 3)), np.ones((12, 33))
    want = image.copy()
    for f in (5, 6):
        for a, b in ((11, 12), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)):
            image[f, [a, b], 0] = image[f, [b, a], 0]
    want[5:7] = want[4]
    repair_swaps(image, world, vis)
    np.testing.assert_allclose(image[:, [11, 12, 23, 24], 0], want[:, [11, 12, 23, 24], 0])


def test_filter_keeps_its_cutoff_on_uneven_frames():
    """A clip that switches from 30 to 240 fps was filtered as if evenly sampled: 12 Hz became 1.5 Hz in one part."""
    t = np.concatenate([np.arange(0, 1, 1 / 30), np.arange(1, 2, 1 / 240)])
    x = np.sin(2 * np.pi * 3.0 * t)                     # 3 Hz: far below the cut-off everywhere
    y = lowpass(x, 240.0, 12.0, t)
    assert np.abs(y - x)[5:-20].max() < 0.06


def test_rotation_turn_is_set_at_foot_plant():
    rot = np.concatenate([np.full(200, 0.0), np.linspace(0, 380, 50), np.full(20, 380.0)])   # walked a circle first
    assert normalise_rotation(rot, 255)[255] == pytest.approx(20.0)


def test_release_across_a_blur_is_not_read_off_the_straight_line():
    fps = 60.0
    t = np.arange(0, 1.2, 1 / fps)
    from test_events import CAL, synthetic_signals
    _, kin = synthetic_signals(fps=fps, t_br=0.9, t_fp=0.76, t_pkh=0.3)
    kin = {k: v[:len(t)] for k, v in kin.items()}
    hand = np.interp(t, [0.0, 0.84, 0.9, 0.94, 1.0, 1.1], [-0.5, -0.4, 0.41, 0.7, 0.3, 0.2])
    valid = (t < 0.875) | (t > 0.975)
    kin["hand_ahead"] = np.interp(t, t[valid], hand[valid])         # bridged by a straight line
    kin["arm_valid"] = valid
    ev = detect_events(t, kin, CAL)
    assert ev.source["br"] == "estimated" and abs(t[ev.br] - 0.9) <= 1.01 / fps


def test_manual_release_moves_the_events_that_depend_on_it():
    from test_events import CAL, synthetic_signals
    t, kin = synthetic_signals()
    kin["arm_valid"] = np.abs(t - 1.5) > 0.06                       # layback not seen: placed relative to release
    auto = detect_events(t, kin, CAL)
    moved = detect_events(t, kin, CAL, {"br": auto.br - 5})
    assert moved.source["br"] == "manual" and moved.br == auto.br - 5
    assert moved.mer == auto.mer - 5 and moved.source["mer"] == "estimated"
    assert any("max layback is placed" in n for n in moved.notes)   # the warning stays after an edit
    kept = detect_events(t, kin, CAL, {"fp": auto.fp - 3})
    assert kept.fp == auto.fp - 3 and kept.br == auto.br and kept.source["fp"] == "manual"


def test_values_no_pitcher_produces_are_recognised():
    d = {"values": list(np.linspace(20, 60, 101)), "sd": 12.0}
    ref = Reference(bundle={"distributions": {"max_hip_shoulder_sep": d}, "distributions_by_fps": {}}, models=None)
    assert ref.plausible("max_hip_shoulder_sep", 75.0, 60.0)
    assert not ref.plausible("max_hip_shoulder_sep", 122.0, 60.0)
    assert ref.plausible("max_hip_shoulder_sep", None, 60.0)


def test_clip_is_ranked_among_pitches_at_its_own_frame_rate():
    ref = Reference(bundle={"distributions": {"max_elbow_ext_velo": {"values": [2000, 2100, 2200], "sd": 1}},
                            "distributions_by_fps": {"60": {"max_elbow_ext_velo": {"values": [1300, 1400, 1500], "sd": 1}}}}, models=None)
    assert ref.percentile("max_elbow_ext_velo", 1400, 60.0) == pytest.approx(50.0)
    assert ref.percentile("max_elbow_ext_velo", 1400, 240.0) == 0.0


def test_layback_is_withheld_when_only_its_time_was_estimated():
    from pitchlab.metrics import compute_metrics
    from pitchlab.kinematics import TRACK_KEYS, Motion
    from synthetic import skeleton
    m = Motion(t=np.arange(60) / 240, pos=np.repeat(skeleton(), 60, axis=0), track={k: np.zeros((60, 3)) for k in TRACK_KEYS},
               track_up=np.array([0.0, 0.0, 1.0]), track_forward=None, track_scale=0.9, heading_known=True, fps=240.0)
    out = compute_metrics(m, kinematics(m), Events(fp=20, mer=40, br=48, source={"mer": "estimated"}))
    assert out["max_shoulder_er"] is None and out["elbow_flexion_mer"] is None
    assert out["lead_knee_flexion_fp"] is not None


@needs_driveline
@needs_reference
@needs_prior
def test_a_trunk_turned_front_to_back_for_a_frame_does_not_spin(trials, reference):
    """The pose model guesses depth; on a real clip it flipped the hips and shoulders front to back in single frames,
    invisible in the picture, and the trunk "rotated" at 3,900 deg/s."""
    tr = pitch(trials)
    fps = 60.0
    clean = kinematics(prepare(driveline_track(tr, "side", fps=fps), "R", "square", None, reference.calibration).motion)
    track = driveline_track(tr, "side", fps=fps)
    ibr = int(np.argmin(np.abs(track.t - tr.events_s["br"])))
    for f in (ibr - 9, ibr - 6, ibr - 5, ibr + 2):
        track.world[f, :, 2] *= -1.0
    prep = prepare(track, "R", "square", None, reference.calibration)
    kin = kinematics(prep.motion)
    near = slice(ibr - 14, ibr + 6)
    for k in ("pelvis_rot_velo", "torso_rot_velo"):
        assert np.abs(kin[k][near] - clean[k][near]).max() < 350.0, k
    assert not prep.motion.measured[ibr + 2, 0]            # reconstructed, and marked so
    assert prep.measured[ibr + 2, 12]                       # its place in the picture was seen all the same


def slowed(tr, speed):
    from copy import deepcopy
    tr = deepcopy(tr)
    tr.t = tr.t / speed
    tr.events_s = {k: v / speed for k, v in tr.events_s.items()}
    return tr


def analysed(track, reference, throws="R"):
    prep = prepare(track, throws, "square", None, reference.calibration)
    kin = kinematics(prep.motion)
    return prep, kin, detect_events(prep.motion.t, kin, calib_for_view(reference.calibration, prep.camera_view))


@needs_driveline
@needs_reference
@needs_prior
def test_a_slow_delivery_is_not_forced_into_lab_tempo(trials, reference):
    """A youth-tempo pitch, perfectly tracked: the prior ran at one speed, called the slow arm an outlier and moved
    release up to 60 ms."""
    tr = slowed(pitch(trials, "R", 2), 0.65)
    prep, _, ev = analysed(driveline_track(tr, "side", fps=60.0), reference)
    assert prep.quality["tracking"]["tempo"] < 0.85
    assert ev.source["br"] == "auto" and abs(prep.motion.t[ev.br] - (tr.events_s["br"] - tr.t[0])) <= 0.025
    normal, _, _ = analysed(driveline_track(pitch(trials, "R", 2), "side", fps=60.0), reference)
    assert normal.quality["tracking"]["tempo"] == pytest.approx(1.0, abs=0.15)


@needs_driveline
@needs_reference
@needs_prior
def test_a_clearly_seen_submarine_arm_is_kept(trials, reference):
    from copy import deepcopy
    tr = deepcopy(pitch(trials))
    for j in (1, 2):                                        # swing the arm plane 60 degrees down about the line to home
        v = tr.pos[:, j] - tr.pos[:, 0]
        a = np.radians(-60.0)
        y, z = v[:, 1].copy(), v[:, 2].copy()
        v[:, 1], v[:, 2] = y * np.cos(a) - z * np.sin(a), y * np.sin(a) + z * np.cos(a)
        tr.pos[:, j] = tr.pos[:, 0] + v
    prep, kin, ev = analysed(driveline_track(tr, "side", fps=60.0), reference)
    near = np.abs(prep.motion.t - prep.motion.t[ev.br]) < 0.15
    assert prep.motion.arm_valid[near].mean() > 0.95 and ev.source["br"] == "auto"


@needs_driveline
@needs_reference
@needs_prior
@pytest.mark.parametrize("legs_away", [0.65, 1.6])
def test_extra_passes_on_a_bystander_are_ignored(trials, reference, legs_away):
    tr = pitch(trials)
    alone, _, want = analysed(driveline_track(tr, "side", fps=60.0), reference)
    track = driveline_track(tr, "side", fps=60.0)
    for _ in range(2):
        other = driveline_track(tr, "side", fps=60.0)
        other.image = np.repeat(track.image[:1], len(track.t), axis=0) + [legs_away * alone.quality["leg_length_px"], 0]
        other.world = np.repeat(track.world[:1], len(track.t), axis=0)
        track.extra.append(other)
    prep, _, ev = analysed(track, reference, "auto")
    assert prep.throws == "R" and prep.camera_view == "side" and abs(ev.br - want.br) <= 1
    assert prep.measured[:, mediapipe_indices("R")].mean() > 0.98


@needs_driveline
@needs_reference
@needs_prior
def test_clip_that_ends_before_release_says_so(trials, reference):
    from pitchlab.metrics import AT_RELEASE, compute_metrics
    tr = pitch(trials)
    track = driveline_track(tr, "side", fps=60.0)
    n = int(np.searchsorted(track.t, tr.events_s["br"] - 0.05))
    for k in ("t", "frame_index", "image", "world", "visibility", "detected"):
        setattr(track, k, getattr(track, k)[:n])
    prep, kin, ev = analysed(track, reference)
    assert not ev.release_in_clip and ev.source["br"] == "estimated" and any("ends before release" in x for x in ev.notes)
    out = compute_metrics(prep.motion, kin, ev)
    assert all(out[k] is None for k in AT_RELEASE) and out["lead_knee_flexion_fp"] is not None


def test_a_foot_plant_set_by_hand_is_never_replaced():
    from pitchlab.events import validate_order
    from test_events import CAL, synthetic_signals
    t, kin = synthetic_signals()
    auto = detect_events(t, kin, CAL)
    ev = detect_events(t, kin, CAL, {"fp": auto.br + 3})            # after release: must be refused, not swapped
    assert ev.fp == auto.br + 3 and ev.source["fp"] == "manual" and ev.br == auto.br
    with pytest.raises(ValueError, match="foot plant must come before"):
        validate_order(ev, len(t))


def test_foot_plant_on_a_foot_nobody_saw_is_marked_estimated():
    from test_events import CAL, synthetic_signals
    t, kin = synthetic_signals()
    fp = detect_events(t, kin, CAL).fp
    kin["foot_seen"] = np.abs(t - t[fp]) > 0.05
    assert detect_events(t, kin, CAL).source["fp"] == "estimated"
