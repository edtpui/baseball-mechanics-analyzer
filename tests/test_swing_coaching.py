"""Result assembly, rule findings and the Claude report call (against a fake client - no API spend)."""
import json
from dataclasses import replace
from types import SimpleNamespace

import anthropic
import numpy as np
import pytest

from conftest import needs_swing_driveline as needs_driveline, needs_swing_reference as needs_reference
from pitchlab.swing import coaching
from pitchlab.swing.coaching import LLMUnavailable, claude_report, findings, rules_report
from pitchlab.swing.events import calib_for_view, detect_events
from pitchlab.swing.kinematics import kinematics
from pitchlab.swing import pipeline
from pitchlab.swing.pipeline import (Options, _finite, assemble, recompute_with_events, swing_check,
                                     swing_failure_message, write_json)
from pitchlab.swing.reference import fps_bucket
from pitchlab.swing.preprocess import prepare
from swing_synthetic import driveline_track


# the hitting data and reference under the pitching tests' fixture names
@pytest.fixture(scope="session")
def trials(swing_trials):
    return swing_trials


@pytest.fixture(scope="session")
def reference(swing_reference):
    return swing_reference

pytestmark = [needs_driveline, needs_reference]
VIDEO = {"width": 1280, "height": 720, "fps": 240.0, "frame_count": 400, "duration_s": 1.7, "codec": "avc1"}


def _swing(trials):
    return next(t for t in trials if t.bats == "R" and np.isfinite(t.events_s["contact"])
                and t.events_s["contact"] - t.t[0] > 1.0 and np.isfinite(t.bat_speed_mph))


@pytest.fixture(scope="module")
def prepared(trials, reference):
    tr = _swing(trials)
    prep = prepare(driveline_track(tr, "side"), "auto", "square", None, reference.calibration)
    kin = kinematics(prep.motion)
    ev = detect_events(prep.motion.t, kin, calib_for_view(reference.calibration, prep.camera_view))
    return prep, ev, tr


@pytest.fixture(scope="module")
def result(prepared, reference):
    prep, ev, tr = prepared
    opts = Options(height_cm=tr.height_m * 100, weight_kg=tr.mass_kg).validate()
    return assemble(prep, ev, reference, opts, VIDEO), tr


def test_assemble_shapes(result):
    r, tr = result
    keys = {m["key"] for m in r["metrics"]}
    assert "hip_shoulder_sep_fp" in keys and len(r["metrics"]) == 25
    measured = [m for m in r["metrics"] if m["value"] is not None]
    assert len(measured) >= 23
    for m in measured:
        assert 0 <= m["percentile"] <= 100
        assert m["rating"] in ("high", "medium", "low")
    assert r["events"]["contact"]["ms_from_contact"] == 0
    assert -250 < r["events"]["fp"]["ms_from_contact"] < -30
    assert r["events"]["load"]["ms_from_contact"] < r["events"]["fp"]["ms_from_contact"]
    assert r["athlete"]["bats"] == "R"
    assert r["reference_group"]["n_swings"] == 677
    assert len(r["series"]["t_ms"]) == len(r["series"]["pelvis_rot_velo"]) == len(r["series"]["hand_speed_mph"]) <= 600
    json.dumps(_finite(r), allow_nan=False)   # what write_json stores must be strict JSON


def test_hand_speed_needs_the_height(prepared, reference):
    prep, ev, _ = prepared
    r = assemble(prep, ev, reference, Options().validate(), VIDEO)
    hand = next(m for m in r["metrics"] if m["key"] == "max_hand_speed")
    assert hand["value"] is None and "height" in hand["unavailable"]
    assert "hand_speed_mph" not in r["series"]
    assert all(p["variant"] == "kinematics" for p in r["predictions"])


def test_predictions_use_body_variant(result):
    r, tr = result
    bat = next(p for p in r["predictions"] if p["target"] == "bat_speed_mph")
    assert bat["variant"] == "kinematics+body"
    assert abs(bat["value"] - tr.bat_speed_mph) < 12      # clean-ish input; loose sanity bound
    assert bat["what_if"] and all(isinstance(w["delta"], float) for w in bat["what_if"])
    assert {p["target"] for p in r["predictions"]} == {"bat_speed_mph", "exit_velo_mph"}


def test_findings_only_from_trusted_metrics(result):
    r, _ = result
    by_key = {m["key"]: m for m in r["metrics"]}
    for f in findings(r["metrics"]):
        assert by_key[f["metric"]]["rating"] != "low"
        assert f["kind"] in ("priority", "strength", "note")
    text = rules_report(r)
    assert text.startswith("## Summary") and "## Priorities" in text


def test_rules_fire_on_extreme_percentiles():
    metrics = [{"key": "hip_shoulder_sep_fp", "value": 5.0, "unit": "deg", "decimals": 0, "percentile": 5.0,
                "rating": "medium", "bat_speed_correlation": -0.08},
               {"key": "max_hip_shoulder_sep", "value": 20.0, "unit": "deg", "decimals": 0, "percentile": 4.0,
                "rating": "high", "bat_speed_correlation": 0.22},
               {"key": "max_trunk_lateral", "value": 40.0, "unit": "deg", "decimals": 0, "percentile": 95.0,
                "rating": "high", "bat_speed_correlation": 0.3},
               {"key": "max_torso_rot_velo", "value": 1500.0, "unit": "deg/s", "decimals": 0, "percentile": 99.0,
                "rating": "low", "bat_speed_correlation": 0.1},
               {"key": "pelvis_torso_timing", "value": -40.0, "unit": "ms", "decimals": 0, "percentile": 1.0,
                "rating": "low", "bat_speed_correlation": None}]
    fs = findings(metrics)
    titles = [f["title"] for f in fs]
    assert "Limited peak hip-shoulder separation" in titles
    assert "Hips and shoulders turning together" not in titles           # suppressed duplicate
    assert "Good side bend" in titles
    assert all(f["metric"] not in ("max_torso_rot_velo", "pelvis_torso_timing") for f in fs)   # low confidence never fires
    sep = next(f for f in fs if f["metric"] == "max_hip_shoulder_sep")
    assert "20 deg" in sep["detail"] and "4th percentile" in sep["detail"] and "r = +0.22 with bat speed" in sep["detail"]


def one(key, value, pct, corr=None):
    return findings([{"key": key, "value": value, "unit": "deg", "decimals": 0, "percentile": pct, "rating": "high",
                      "bat_speed_correlation": corr}])


def test_findings_say_what_the_sign_means():
    # separation at foot plant does not go with bat speed in the Driveline sample: a note that claims nothing
    behind = one("hip_shoulder_sep_fp", -3.0, 5.0, -0.08)[0]
    assert behind["kind"] == "note" and "3 deg behind the shoulders" in behind["detail"]
    assert "swung faster" not in behind["detail"] and "-3" not in behind["detail"]
    # still closed shoulders are not "opening early", whatever their percentile
    closed = one("torso_rotation_fp", -14.0, 90.0)
    assert [f["kind"] for f in closed] == ["note"] and "still 14 deg closed" in closed[0]["detail"]
    opened = one("torso_rotation_fp", 9.0, 95.0)
    assert [f["title"] for f in opened] == ["Shoulders opening early"] and "turned 9 deg toward" in opened[0]["detail"]
    assert "lands 12 deg away from the plate" in one("stride_angle", -12.0, 3.0)[0]["detail"]
    assert one("stride_angle", -1.0, 95.0) == []             # the most closed of the group, yet not closed
    assert "bends a further 6 deg" in one("lead_knee_extension", -6.0, 10.0)[0]["detail"]


def test_series_and_timeline(result):
    r, _ = result
    assert len(r["timeline_ms"]) == r["video"]["samples"]
    assert r["timeline_ms"][r["events"]["contact"]["sample"]] == 0
    assert len(r["series"]["hands_measured"]) == len(r["series"]["t_ms"])
    assert all(isinstance(x, bool) for x in r["series"]["hands_measured"])


def test_comparison_uses_the_clip_frame_rate_and_view(reference):
    assert [fps_bucket(f) for f in (240, 120, 60, 50, 30, 24)] == ["240", "120", "60", "60", "30", "30"]
    d = {f: reference.condition(f)["distributions"]["max_lead_arm_speed"] for f in (30, 240)}
    v = d[30]["percentiles"]["50"]                           # an average hitter filmed at 30 fps ...
    assert reference.percentile("max_lead_arm_speed", v, 30.0) == pytest.approx(50, abs=1.5)
    assert reference.percentile("max_lead_arm_speed", v, 240.0) < 40           # ... looked slow against 240 fps
    q = d[240]["quantiles"]
    assert reference.percentile("max_lead_arm_speed", q[0] - 1) == 0
    assert reference.percentile("max_lead_arm_speed", q[-1] + 1) == 100
    order = {"low": 0, "medium": 1, "high": 2}
    fp = [k for k in reference.condition(240)["ratings"] if k.endswith("_fp")]
    assert sum(order[reference.rating(k, 240, "behind")] for k in fp) <= sum(order[reference.rating(k, 240)] for k in fp)


def test_implausible_values_are_withheld(prepared, reference):
    prep, ev, _ = prepared
    assert reference.implausible("pelvis_rotation_contact", -99.0, 240.0)
    assert not reference.implausible("pelvis_rotation_contact", 60.0, 240.0)
    motion = replace(prep.motion, pos=prep.motion.pos.copy())
    hips = [6, 9]
    motion.pos[ev.contact, hips] = motion.pos[ev.contact, hips[::-1]]          # hips exchanged on the contact frame
    r = assemble(replace(prep, motion=motion), ev, reference, Options().validate(), VIDEO)
    m = next(m for m in r["metrics"] if m["key"] == "pelvis_rotation_contact")
    assert m["value"] is None and "tracking must have failed" in m["unavailable"]


def test_clip_ending_before_contact_hides_contact_metrics(prepared, reference):
    prep, ev, _ = prepared
    r = assemble(prep, replace(ev, contact_in_clip=False), reference, Options().validate(), VIDEO)
    by_key = {m["key"]: m for m in r["metrics"]}
    for k in ("lead_knee_extension", "pelvis_rotation_contact", "fp_to_contact_time"):
        assert by_key[k]["value"] is None and by_key[k]["unavailable"] == "The clip ends at or before contact."
    assert all(f["metric"] != "lead_knee_extension" for f in r["findings"])


def test_slow_motion_without_the_capture_rate_is_refused(prepared, reference):
    prep, ev, tr = prepared
    ok = swing_check(prep, kinematics(prep.motion), ev, reference)
    assert ok["ratio"] > 0.7 and not ok["fail"] and not ok["warn"]
    track = driveline_track(tr, "side")
    track.t = np.arange(len(track.t)) / 30.0
    slow = prepare(track, "auto", "square", None, reference.calibration)
    kin = kinematics(slow.motion)
    slow_ev = detect_events(slow.motion.t, kin, calib_for_view(reference.calibration, slow.camera_view))
    chk = swing_check(slow, kin, slow_ev, reference)
    assert chk["fail"] and "Capture frame rate" in swing_failure_message(chk)
    # hands not seen: the hips give it away, and real speed with blurred hands is not refused
    unseen = {"hands_valid": np.zeros(len(slow.motion.t), dtype=bool)}
    by_hips = swing_check(slow, kin | unseen, slow_ev, reference)
    assert by_hips["signal"] == "hips" and by_hips["fail"]
    real = swing_check(prep, kinematics(prep.motion) | {"hands_valid": np.zeros(len(prep.motion.t), dtype=bool)}, ev, reference)
    assert real["signal"] == "hips" and not real["warn"]


def test_recompute_keeps_notes_and_manual_events(trials, reference, tmp_path, monkeypatch):
    tr = _swing(trials)
    track = driveline_track(tr, "side", fps=120.0)
    keep = track.t >= tr.events_s["contact"] - 0.42                 # starts after the leg lift: warnings
    for name in ("t", "frame_index", "image", "world", "visibility", "detected"):
        setattr(track, name, getattr(track, name)[keep])
    prep = prepare(track, "auto", "square", None, reference.calibration)
    ev = detect_events(prep.motion.t, kinematics(prep.motion), calib_for_view(reference.calibration, "side"))
    before = assemble(prep, ev, reference, Options().validate(), VIDEO | {"decoded_path": "clip.mp4"})
    write_json(tmp_path / "result.json", before)
    track.save(tmp_path / "pose.npz")
    monkeypatch.setattr(pipeline, "render_keyframes", lambda *a, **k: {})
    monkeypatch.setattr(pipeline, "get_reference", lambda: reference)
    ct = before["events"]["contact"]["sample"]
    r = recompute_with_events(tmp_path, Options().validate(), tmp_path / "clip.mp4", {"contact": ct + 1})
    assert r["events"]["contact"]["sample"] == ct + 1 and r["events"]["contact"]["source"] == "manual"
    late = [w for w in before["quality"]["warnings"] if "within 0.4 s of the clip start" in w]
    assert late and late[0] in r["quality"]["warnings"]
    # a second edit leaves the first one alone
    fp = r["events"]["fp"]["sample"] - 2
    r = recompute_with_events(tmp_path, Options().validate(), tmp_path / "clip.mp4", {"fp": fp})
    assert (r["events"]["contact"]["sample"], r["events"]["fp"]["sample"]) == (ct + 1, fp)
    assert r["events"]["contact"]["source"] == r["events"]["fp"]["source"] == "manual"
    with pytest.raises(ValueError):
        recompute_with_events(tmp_path, Options().validate(), tmp_path / "clip.mp4", {"fp": ct + 2})


class FakeClient:
    def __init__(self, response=None, exc=None, api_key="sk-ant-test"):
        self.api_key = api_key
        self.calls = []
        self._response, self._exc = response, exc
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        if self._exc:
            raise self._exc
        return self._response


def fake_response(text="## Summary\nGood.", stop="end_turn", model="claude-opus-5-5", stop_details=None):
    return SimpleNamespace(stop_reason=stop, stop_details=stop_details,
                           content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
                           model=model, usage=SimpleNamespace(input_tokens=1200, output_tokens=400), _request_id="req_test")


def test_claude_report_request_shape(monkeypatch, result):
    r, _ = result
    fake = FakeClient(fake_response())
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: fake)
    out = claude_report(r)
    assert out["text"].startswith("## Summary") and out["source"] == "claude"
    kw = fake.calls[0]
    assert kw["model"] == coaching.ANTHROPIC_MODEL
    assert kw["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in kw["betas"]
    assert kw["output_config"] == {"effort": "medium"}
    assert kw["max_tokens"] >= 16000                 # adaptive thinking counts against the cap
    assert "thinking" not in kw and "temperature" not in kw
    payload = json.loads(kw["messages"][0]["content"])
    assert {"metrics", "automatic_findings", "model_estimates", "data_quality_warnings", "reference_group"} <= set(payload)
    assert all(m["rating"] in ("high", "medium", "low") for m in payload["metrics"])


def test_fallback_model_is_reported(monkeypatch, result):
    r, _ = result
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: FakeClient(fake_response(model="claude-opus-4-8")))
    assert claude_report(r)["model"] == "claude-opus-4-8"


def test_claude_refusal_and_missing_credentials(monkeypatch, result):
    r, _ = result
    refusal = fake_response(stop="refusal", stop_details=SimpleNamespace(category="cyber", explanation=""))
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: FakeClient(refusal))
    with pytest.raises(LLMUnavailable, match=r"declined.*cyber"):
        claude_report(r)

    def no_key(**kw):
        raise anthropic.AnthropicError("no credentials")
    monkeypatch.setattr(anthropic, "Anthropic", no_key)
    with pytest.raises(LLMUnavailable, match="ANTHROPIC_API_KEY"):
        claude_report(r)

    unconfigured = FakeClient(fake_response(), api_key=None)          # SDK builds a client with no credentials
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: unconfigured)
    with pytest.raises(LLMUnavailable, match="ANTHROPIC_API_KEY"):
        claude_report(r)
    assert unconfigured.calls == []                                     # no request was attempted

    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: FakeClient(exc=anthropic.APIConnectionError(request=SimpleNamespace())))
    with pytest.raises(LLMUnavailable, match="reach"):
        claude_report(r)
