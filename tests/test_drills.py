"""Drill recommendations: three sourced ones per fault, none twice, low confidence flagged, shaky events named."""
import pytest

from pitchlab import coaching, drills
from pitchlab.metrics import METRICS
from pitchlab.swing import coaching as swing_coaching
from pitchlab.swing.metrics import METRICS as SWING_METRICS

SPORTS = {"pitching": (coaching, drills.PITCHING, METRICS), "swing": (swing_coaching, drills.SWING, SWING_METRICS)}


def metric(key, percentile, value=1.0, rating="high"):
    return {"key": key, "label": key, "unit": "deg", "decimals": 0, "value": value, "percentile": percentile, "rating": rating,
            "typical": {"25": 4.0, "75": 19.0}}


def result(sport, metrics, fps=240.0, sources=None, level=None):
    mod = SPORTS[sport][0]
    names = ("pkh", "fp", "mer", "br") if sport == "pitching" else ("lift", "load", "fp", "contact")
    return {"metrics": metrics, "findings": mod.findings(metrics), "video": {"fps_effective": fps}, "athlete": {"level": level},
            "events": {n: {"sample": 1, "source": (sources or {}).get(n, "auto")} for n in names}}


FAULTS = [(s, k, d) for s, table in drills.SPORTS.items() for k, v in table.items() for d in v]


@pytest.mark.parametrize("sport", SPORTS)
def test_every_priority_rule_is_a_fault_with_drills(sport):
    mod, table, metrics = SPORTS[sport]
    assert {(r.metric, r.direction) for r in mod.RULES if r.kind == "priority"} <= {(k, d) for k, v in table.items() for d in v}
    assert set(table) <= {m.key for m in metrics}


@pytest.mark.parametrize("sport,key,direction", FAULTS)
def test_every_fault_gets_three_different_drills(sport, key, direction):
    got = drills.for_fault(sport, key, direction)
    assert len({d["id"] for d in got}) == 3
    own = len(drills.candidates(sport, key, direction))
    assert sum(1 for d in got if d["related"]) == max(0, 3 - own)         # borrowed only when there are too few, and marked
    assert all(d["sport"] in (sport, "both") for d in got)


def test_library_only_holds_driveline_and_tread_drills_with_a_link():
    lib = drills.library()
    assert len({d["id"] for d in lib}) == len(lib) == len({(d["name"], d["org"], d["sport"]) for d in lib})
    hosts = ("https://www.youtube.com/watch?v=", "https://www.drivelinebaseball.com/", "https://drivelinebaseball.com/",
             "https://treadathletics.com/", "https://cdn.shopify.com/s/files/1/0952/2295/6313/files/")      # Driveline's shop files
    for d in lib:
        assert d["org"] in ("Driveline", "Tread") and d["url"].startswith(hosts) and d["source_title"], d["id"]
        assert 2 <= len(d["steps"]) <= 5 and d["metrics"], d["id"]
        assert "towel" not in d["name"].lower()                          # both sources advise against the towel drill
        for m in d["metrics"]:
            sports = drills.SPORTS if d["sport"] == "both" else [d["sport"]]
            assert m["basis"] in ("stated", "inferred") and m["why"], d["id"]
            assert any(m["direction"] in drills.SPORTS[s].get(m["key"], {}) for s in sports), d["id"]


def test_reliable_numbers_come_first_and_low_confidence_is_flagged():
    r = result("pitching", [metric("max_hip_shoulder_sep", 1, rating="low"), metric("stride_length", 20), metric("lead_knee_extension", 3),
                            metric("max_pelvis_rot_velo", 60), metric("arm_slot", 2)])
    out = drills.recommend("pitching", r)["focus"]
    assert [(f["metric"], f["low_confidence"]) for f in out] == [("lead_knee_extension", False), ("stride_length", False),
                                                                 ("max_hip_shoulder_sep", True)]
    assert out[0]["value"] == 1.0 and out[0]["typical"] == [4.0, 19.0]


@pytest.mark.parametrize("sport", SPORTS)
def test_three_each_then_repeats_are_removed_and_named(sport):
    metrics = [metric(k, 5 if d == "low" else 95, value=-9.0 if d == "low" else 9.0) for s, k, d in FAULTS if s == sport]
    out = drills.recommend(sport, result(sport, metrics))["focus"]
    assert len(out) == len(metrics)                                      # nothing is capped
    ids = [d["id"] for f in out for d in f["drills"]]
    assert len(ids) == len(set(ids))
    for i, f in enumerate(out):
        assert len(f["drills"]) + len(f["also"]) == 3
        for a in f["also"]:
            assert a["focus"] <= i and a["name"] in [d["name"] for d in out[a["focus"] - 1]["drills"]]


def test_numbers_that_were_not_measured_give_no_drill():
    out = drills.recommend("pitching", result("pitching", [metric("stride_length", None, value=None)]))
    assert out == {"focus": [], "metrics": 1, "measured": 0}


@pytest.mark.parametrize("fps,sources,events", [
    (240.0, {}, None),
    (60.0, {}, ["fp"]),                                 # foot plant can be a few frames off at 60 fps
    (60.0, {"br": "estimated"}, ["fp", "br"]),
    (60.0, {"fp": "manual"}, None),                     # the user has checked it
    (240.0, {"br": "estimated"}, ["br"]),
])
def test_drill_says_which_event_to_check_first(fps, sources, events):
    out = drills.recommend("pitching", result("pitching", [metric("lead_knee_extension", 3)], fps, sources))["focus"][0]
    assert (out["check"] and out["check"]["events"]) == events


def test_swing_note_that_is_not_a_fault_has_no_drill():
    r = result("swing", [metric("torso_rotation_fp", 95, value=-10.0)])
    assert r["findings"] and drills.recommend("swing", r)["focus"] == []
    assert drills.recommend("swing", result("swing", [metric("torso_rotation_fp", 95, value=10.0)]))["focus"]


# ------------------------------------------------------------------ served with a result, and the pages that show them
def test_api_adds_drills_to_results_of_any_age(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from pitchlab import server
    from pitchlab.pipeline import Options
    from pitchlab.storage import read_json, write_json
    aid, d = server.jobs.create("x.mp4", ".mp4", Options().validate())
    try:
        write_json(d / "result.json", result("pitching", [metric("lead_knee_extension", 3)], 60.0) | {"analysis_version": "0.1.0"})
        server.jobs._write_meta(aid, status="done")
        with TestClient(server.app) as c:
            got = c.get(f"/api/analyses/{aid}").json()["result"]["drills"]
        assert len(got["focus"][0]["drills"]) == 3 and got["focus"][0]["check"]["events"] == ["fp"]
        assert "drills" not in read_json(d / "result.json")          # worked out when served, never stored
    finally:
        server.jobs.delete(aid)


def test_every_tour_stop_exists_on_the_pages():
    """A stop that points at nothing is skipped silently, so a renamed part would quietly drop out of the tour."""
    import re

    from pitchlab.server import STATIC_DIR
    src = {n: (STATIC_DIR / f"{n}.js").read_text(encoding="utf-8") for n in ("tour", "app", "swing", "flight", "drills", "bat")}
    stops = set(re.findall(r"data-tour=(\w+)", src["tour"]))
    assert stops == {"capture", "body", "player", "events", "warnings", "metrics", "drills", "bat"}

    def tagged(text):
        return set(re.findall(r'"data-tour": "(\w+)"', text)) | set(re.findall(r'dataset\.tour = "(\w+)"', text)) \
            | set(re.findall(r'tagged\([^)]*"(\w+)"\)', text))
    assert stops - {"bat"} <= tagged(src["app"]) | tagged(src["drills"])        # only swings have a bat
    assert stops <= tagged(src["swing"]) | tagged(src["drills"]) | tagged(src["bat"])
    assert {"capture", "player", "events", "warnings"} <= tagged(src["flight"])
