"""The bat: found in the picture, fitted in 3D, and described with the numbers a known swing must give."""
import cv2
import numpy as np
import pytest

from conftest import needs_swing_driveline, needs_swing_reference
from pitchlab.swing import bat as B
from pitchlab.swing import bat_detect, bat_metrics, bat_track

BAT = 33 * B.IN


def swing(seed=0, turn=None, tilt=None, speed=None):
    """A bat turning about the hands in a tilted plane, speeding up into contact at t = 0. Returns (t, hand, sweet, wrists)."""
    r = np.random.default_rng(seed)
    tilt = np.radians(r.normal(35, 5)) if tilt is None else tilt
    w = r.normal(42, 3) if speed is None else speed              # rad/s at contact
    t = np.arange(-0.30, 0.10, 1 / 360)
    a0 = np.radians(r.normal(0, 8)) if turn is None else turn
    angle = a0 + w * np.where(t < 0, 0.06 * (np.exp(t / 0.06) - 1), t * 0.8)
    flat = np.stack([np.sin(angle), -np.cos(angle), np.zeros_like(t)], axis=1)          # toward the plate at contact
    c, s = np.cos(tilt), np.sin(tilt)
    d = flat @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    hand = np.stack([0.5 * t, 0 * t, 1.0 - 0.3 * t], axis=1) + r.normal(0, 0.01, 3)
    return t, hand, hand + (BAT - B.HAND_FROM_KNOB - B.SWEET_FROM_END) * d, hand + np.array([-0.05, 0.05, 0.0]), w, tilt


@pytest.fixture(scope="module")
def prior():
    s = [swing(i) for i in range(80)]
    return B.learn([x[:4] for x in s], list(range(80)), 12)


def seen_by(cam, t, hand, sweet, wrists, fps=240):
    tt = np.arange(-0.27, 0.07, 1 / fps)
    at = lambda x: np.stack([np.interp(tt, t, c) for c in x.T], axis=1)      # noqa: E731
    zero = np.array([np.interp(0.0, t, c) for c in hand.T])
    h, u = at(hand) - zero, at(sweet - hand)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    reach = BAT - B.HAND_FROM_KNOB
    n = len(tt)
    return B.BatObs(tt, cam.project(h + reach * u), np.full(n, 3.0), np.full(n, 3.0), cam.project(h + (reach - 0.33) * u), cam.project(at(wrists) - zero), np.full(n, 10.0))


@pytest.mark.parametrize("yaw", [0.0, np.pi / 2])
def test_fit_recovers_a_swing_it_has_not_seen(prior, yaw):
    t, hand, sweet, wrists, w, tilt = swing(500, tilt=np.radians(38), speed=45)
    cam = B.Camera(yaw + np.radians(4), np.radians(3), 0.0, 300.0, 1 / 4.0, 700.0, 400.0, False, (640.0, 360.0))
    obs = seen_by(cam, t, hand, sweet, wrists)
    obs.tip[10:14] += 120                                    # a few plainly wrong frames
    f = B.fit(prior, obs, 0.012, yaw, 330.0, False, (640.0, 360.0), BAT)
    p = f.until_contact()
    k = np.argmin(abs(t))
    v = np.diff(sweet[:k + 1], axis=0) * 360
    true = np.linalg.norm(1.5 * v[-1] - 0.5 * v[-2])            # carried on to contact itself
    assert np.linalg.norm(p["sweet_v"][-1]) == pytest.approx(true, rel=0.06)
    assert abs(f.contact_t) < 0.004
    assert not f.used[10:14].any() and f.used.mean() > 0.8


def test_left_handed_swing_is_the_mirror_image(prior):
    t, hand, sweet, wrists, *_ = swing(501)
    cam = B.Camera(np.pi, 0.0, 0.0, 300.0, 1 / 4.0, 640.0, 360.0, True, (640.0, 360.0))
    f = B.fit(prior, seen_by(cam, t, hand, sweet, wrists), 0.0, np.pi, 300.0, True, (640.0, 360.0), BAT)
    assert np.linalg.norm(f.path(np.array([-0.02]))["tip"][0] - f.path(np.array([-0.02]))["hand"][0]) == pytest.approx(BAT - B.HAND_FROM_KNOB, abs=0.01)
    assert abs(f.contact_t) < 0.004 and f.used.mean() > 0.8
    # the camera on a left-hander's open side sees the pitcher on the left
    ahead = f.camera.project(np.array([[0.0, 0, 0], [0.3, 0, 0]]))
    assert ahead[1, 0] < ahead[0, 0]


def circle(tilt_deg, attack_deg, speed=30.0, radius=1.0):
    """The sweet spot on a circle in a tilted plane, moving at `attack_deg` at the end."""
    tau = np.append(np.arange(-0.15, -1e-6, 0.002), 0.0)
    ramp = np.clip((tau + 0.15) / 0.05, 0.05, 1)
    s = np.cumsum(ramp * speed * np.gradient(tau))
    tl = np.radians(tilt_deg)
    a = np.arcsin(np.sin(np.radians(attack_deg)) / np.sin(tl)) + (s - s[-1]) / radius
    e1, e2 = np.array([1.0, 0, 0]), np.array([0, np.cos(tl), np.sin(tl)])
    pos = radius * (np.sin(a)[:, None] * e1 - np.cos(a)[:, None] * e2)
    v = (ramp * speed)[:, None] * (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2)
    return {"tau": tau, "sweet": pos, "tip": pos * 1.2, "dir": pos / radius, "dir_v": v / radius, "hand_v": v * 0.3, "sweet_v": v, "tip_v": v * 1.2}


def test_numbers_of_a_known_path():
    m = bat_metrics.bat_metrics(circle(40, 9))
    assert m["bat_speed"] == pytest.approx(30 * B.MPS_TO_MPH, rel=1e-3)
    assert m["attack_angle"] == pytest.approx(9, abs=0.1)
    assert m["swing_tilt"] == pytest.approx(40, abs=0.5)
    assert m["on_plane"] == 100
    assert m["bat_turn_speed"] == pytest.approx(np.degrees(30), rel=1e-3)
    assert m["hand_speed"] == pytest.approx(9 * B.MPS_TO_MPH, rel=1e-3)
    down = bat_metrics.bat_metrics(circle(40, -12))
    assert down["attack_angle"] == pytest.approx(-12, abs=0.1)


# ------------------------------------------------------------------------------------------------ in the picture
def film(fps=240, w=640, h=480, bat_px=180, blur=8):
    """A light bat sweeping round fixed hands in front of a busy, still background, each frame averaged over its exposure."""
    r = np.random.default_rng(3)
    bg = cv2.resize(r.integers(20, 140, (h // 16, w // 16, 3), np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    hands, t = np.array([320.0, 230.0]), np.arange(0, 0.16, 1 / fps)
    angle = lambda x: np.radians(-80) - 2600 * np.radians(1) * x                 # noqa: E731
    frames, tips = [], []
    for x in t:
        acc = np.zeros((h, w, 3), np.float32)
        for q in np.linspace(-0.25, 0.25, blur) / fps:
            f = bg.copy()
            d = np.array([np.cos(angle(x + q)), np.sin(angle(x + q))])
            a, m, b = hands - 0.15 * bat_px * d, hands + 0.35 * bat_px * d, hands + 0.85 * bat_px * d
            cv2.line(f, tuple(a.astype(int)), tuple(m.astype(int)), (60, 60, 60), 5, cv2.LINE_AA)
            cv2.line(f, tuple(m.astype(int)), tuple(b.astype(int)), (190, 220, 230), 13, cv2.LINE_AA)
            acc += f
        frames.append((acc / blur).astype(np.uint8))
        tips.append(hands + 0.85 * bat_px * np.array([np.cos(angle(x)), np.sin(angle(x))]))
    return np.array(frames), t, np.tile(hands, (len(t), 1)), np.array(tips), bat_px


@pytest.mark.parametrize("fps", [240, 120])
def test_finds_a_blurred_bat(fps):
    frames, t, hands, tips, px = film(fps)
    lag = max(1, round(bat_detect.LAG_S * fps))
    fg = np.stack([bat_detect.moving(frames, k, lag) for k in range(len(frames))])
    rough = bat_detect.track(frames, t, hands + [12, -8], px, 0.0, fg)           # the hands are only roughly known
    err = [np.hypot(*(bat_detect.refine(fg[k], rough.grip[k], rough.tip[k], px)[1] - tips[k])) for k in range(len(t))]
    assert np.median(err) < 0.06 * px and np.percentile(err, 80) < 0.15 * px


def test_nothing_moving_gives_no_confident_bat():
    frames, t, hands, _, px = film()
    still = np.repeat(frames[:1], len(frames), axis=0)
    assert bat_detect.track(still, t, hands, px).score.max() < 0.2


# ------------------------------------------------------------------------------------------------ marks and failures
def _seen(prior):
    t, hand, sweet, wrists, *_ = swing(502)
    cam = B.Camera(0.0, 0.0, 0.0, 300.0, 1 / 4.0, 640.0, 360.0, False, (640.0, 360.0))
    obs = seen_by(cam, t, hand, sweet, wrists)
    return bat_track.Seen(np.arange(len(obs.t)) + 50, obs, 300.0, (640.0, 360.0), 0.0, np.radians(8), False, 0.005, 0.0)


def test_marks_rescue_a_clip_where_the_bat_was_lost(prior, monkeypatch, tmp_path):
    monkeypatch.setattr(bat_track, "load_bat_prior", lambda p: prior)
    seen = _seen(prior)
    good_tip, good_low = seen.obs.tip.copy(), seen.obs.low.copy()
    r = np.random.default_rng(0)
    seen.obs.tip[:] = seen.obs.hands + r.normal(0, 150, good_tip.shape)          # nothing usable was found
    seen.obs.low[:] = seen.obs.tip + r.normal(0, 60, good_tip.shape)
    seen.save(tmp_path / "bat.npz")
    seen = bat_track.Seen.load(tmp_path / "bat.npz")                             # what a correction works from
    marks = []
    for k in range(20, 72, 5):
        d = good_tip[k] - good_low[k]
        marks.append({"sample": int(seen.sample[k]), "tip": good_tip[k].tolist(), "knob": (good_tip[k] - 2.4 * d).tolist()})
    f = bat_track.refit(seen, None, BAT, marks)
    miss = np.linalg.norm(f.camera.project(f.path(seen.obs.t)["tip"]) - good_tip, axis=1)
    assert np.median(miss[20:72]) < 15
    assert bat_track.failure(f, seen, 240.0, marks) is None                       # and the page shows it
    assert bat_track.failure(f, seen, 240.0) is not None                          # the automatic track alone would not do
    with pytest.raises(ValueError, match="too far from contact"):
        bat_track.refit(seen, None, BAT, [{"sample": 5, "tip": [0, 0], "knob": [50, 50]}])


def test_low_frame_rates_and_lost_bats_are_refused(prior):
    seen = _seen(prior)
    f = B.fit(prior, seen.obs, 0.0, 0.0, 300.0, False, seen.centre, BAT)
    assert bat_track.failure(f, seen, 240.0) is None
    assert "30 fps" in bat_track.failure(f, seen, 30.0)
    f.used[:] = False
    assert "could not be followed" in bat_track.failure(f, seen, 240.0)
    assert "not found" in bat_track.failure(None, seen, 240.0)


def test_the_last_60_ms_decide_whether_it_was_a_bat(prior):
    """Forearms can pass for a slow bat earlier in the swing; nothing but a bat is that fast at the end."""
    seen = _seen(prior)
    f = B.fit(prior, seen.obs, 0.0, 0.0, 300.0, False, seen.centre, BAT)
    late = (seen.obs.t > -0.055) & (seen.obs.t < 0.0)
    f.used[np.flatnonzero(late)[::2]] = False
    assert "could not be followed" in bat_track.failure(f, seen, 240.0)


def test_a_clip_that_ends_before_contact_gives_no_contact_numbers(prior):
    seen = _seen(prior)
    f = B.fit(prior, seen.obs, 0.0, 0.0, 300.0, False, seen.centre, BAT)
    keep = seen.obs.t < -0.05
    seen.obs = bat_track.replace(seen.obs, **{k: getattr(seen.obs, k)[keep] for k in ("t", "tip", "tip_sd_along", "tip_sd_across", "low", "hands", "hands_sd")})
    f.used = f.used[keep]
    assert "ends before" in bat_track.failure(f, seen, 240.0)


@pytest.mark.parametrize("bats,ahead,view,yaw,spin,facing", [
    ("R", 1, "side", 0, -1, True), ("L", -1, "side", 180, 1, True),          # from the open side
    ("R", -1, "side", 180, 1, False), ("L", 1, "side", 0, -1, False),        # from behind the hitter's back
    ("R", None, "behind", 90, 0, False), ("L", None, "front", -90, 0, False)])
def test_camera_heading_follows_where_the_pitcher_is(bats, ahead, view, yaw, spin, facing):
    from types import SimpleNamespace as N
    prep = N(bats=bats, camera_view=view, motion=N(track_forward=None if ahead is None else np.array([ahead, 0.0])))
    got = bat_track.heading(prep)
    assert np.degrees(got[0]) == pytest.approx(yaw) and got[1:] == (spin, facing)


def test_uncertainty_survives_a_covariance_at_rounding_level(prior):
    seen = _seen(prior)
    f = B.fit(prior, seen.obs, 0.0, 0.0, 300.0, False, seen.centre, BAT)
    f.cov = f.cov - 1e-10 * np.eye(len(f.cov)) + 1e-12 * np.triu(np.ones_like(f.cov))
    assert np.isfinite([bat_metrics.bat_metrics(s.until_contact())["bat_speed"] for s in f.samples(5)]).all()


def test_percentile_of_a_shared_maximum_is_the_middle():
    table = {"1": 50.0, "50": 80.0, "90": 100.0, "99": 100.0}
    assert bat_track._percentile(table, 100.0) == 95.0
    assert bat_track._percentile(table, 80.0) == 50.0


@pytest.mark.parametrize("bad", ["NaN", "1.5", "-0.1", "Infinity"])
def test_marks_outside_the_picture_are_rejected(bad):
    from pydantic import ValidationError
    from pitchlab.swing.api import BatMark
    with pytest.raises(ValidationError):
        BatMark.model_validate({"sample": 3, "tip": [float(bad), 0.5], "knob": [0.1, 0.1]})


# ------------------------------------------------------------------------------------------------ against the lab
@needs_swing_driveline
@needs_swing_reference
def test_matches_drivelines_own_bat_numbers():
    ref = bat_track.bat_reference()
    if ref is None:
        pytest.skip("bat reference not built")
    assert ref["validity"]["bat_speed"]["r"] > 0.85 and ref["validity"]["attack_angle"]["r"] > 0.94
    assert 0.0 < ref["sensor"]["bias"] < 3.0                # bat speed is close to what a bat sensor says
    side = ref["accuracy"]["side"]["240"]
    assert side["bat_speed"]["median_error"] < 3 and side["attack_angle"]["median_error"] < 3 and side["contact_ms"]["median_error"] < 3
