"""Recommended drills: for every metric that falls outside the middle half of the lab group, on its faulty side, three
drills from the library, and afterwards no drill shown twice.

The library (drill_library.json) holds only drills published by Driveline Baseball or Tread Athletics, each with a link
to where it is taught; nothing in it was made up here. Which metric a drill serves follows from the purpose its source
gives; `basis` says whether the source names that purpose or it was inferred from it.

Metrics rated low are included, with a warning: the number may be wrong, so the drill may not be needed. Metrics that
were not measured at all have no value to judge and are left out. Drills are worked out whenever a result is served, not
stored with it, so older analyses get them too.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

LIBRARY = Path(__file__).with_name("drill_library.json")
PER_FAULT = 3
LOW, HIGH = 25.0, 75.0      # percentiles: outside the middle half of the reference group
LOW_FPS = 100.0             # below this, foot plant can be a few frames off

# metric -> faulty direction -> what to call it. Directions that are style rather than fault are left out on purpose
# (arm slot, how deep a hitter's front knee bends in the stride...).
PITCHING = {
    "stride_length": {"low": "Short stride"},
    "stride_angle": {"high": "Landing closed, across the body", "low": "Landing open"},
    "lead_knee_flexion_br": {"high": "Front knee still bent at release"},
    "lead_knee_extension": {"low": "Front leg not blocking"},
    "max_pelvis_fwd_velo": {"low": "Slow move down the mound"},
    "pelvis_rotation_fp": {"low": "Hips not open enough at landing"},
    "torso_rotation_fp": {"high": "Shoulders opening early"},
    "hip_shoulder_sep_fp": {"low": "Little hip-shoulder separation at landing"},
    "max_hip_shoulder_sep": {"low": "Little peak hip-shoulder separation"},
    "trunk_flexion_fp": {"high": "Leaning forward at landing"},
    "trunk_flexion_br": {"low": "Upright trunk at release"},
    "trunk_lateral_br": {"high": "Large lean to the glove side at release", "low": "Little lean to the glove side at release"},
    "shoulder_abduction_fp": {"low": "Throwing elbow low at landing"},
    "shoulder_horiz_abduction_fp": {"low": "Little scap load at landing", "high": "Elbow far behind the body at landing"},
    "shoulder_er_fp": {"low": "Arm late at landing"},
    "elbow_flexion_fp": {"low": "Arm too straight at landing"},
    "max_shoulder_er": {"low": "Limited layback"},
    "elbow_flexion_mer": {"low": "Forearm flying out at layback"},
    "max_pelvis_rot_velo": {"low": "Slow hip rotation"},
    "max_torso_rot_velo": {"low": "Slow trunk rotation"},
    "max_elbow_ext_velo": {"low": "Slow elbow extension"},
    "max_shoulder_ir_velo": {"low": "Slow arm rotation into release"},
    "pelvis_torso_timing": {"low": "Trunk turning too soon after the hips"},
    "fp_to_br_time": {"high": "Slow from landing to release"},
}
SWING = {
    "stride_length": {"low": "Short stride"},
    "stride_angle": {"high": "Closed stride", "low": "Open stride, in the bucket"},
    "lead_knee_flexion_contact": {"high": "Soft front knee at contact"},
    "lead_knee_extension": {"low": "Front leg not bracing"},
    "max_pelvis_fwd_velo": {"low": "Little forward move"},
    "pelvis_rotation_load": {"high": "Little hip coil"},
    "torso_rotation_load": {"high": "Little shoulder coil"},
    "pelvis_rotation_fp": {"low": "Hips not opening by landing"},
    "torso_rotation_fp": {"high": "Shoulders opening early"},
    "hip_shoulder_sep_fp": {"low": "Little hip-shoulder separation at landing"},
    "max_hip_shoulder_sep": {"low": "Little peak hip-shoulder separation"},
    "pelvis_rotation_contact": {"low": "Hips under-rotated at contact"},
    "trunk_flexion_load": {"low": "Too upright in the load"},
    "max_trunk_lateral": {"low": "Little side bend"},
    "rear_shoulder_abduction_fp": {"low": "Back elbow tucked early"},
    "lead_elbow_flexion_contact": {"high": "Front arm still bent at contact"},
    "max_pelvis_rot_velo": {"low": "Slow hip rotation"},
    "max_torso_rot_velo": {"low": "Slow shoulder rotation"},
    "max_lead_arm_speed": {"low": "Slow front arm"},
    "max_hand_speed": {"low": "Slow hands"},
    "pelvis_torso_timing": {"low": "Shoulders firing with the hips"},
    "fp_to_contact_time": {"high": "Slow from landing to contact"},
}
SPORTS = {"pitching": PITCHING, "swing": SWING}
WITH_BALL = {"throwing", "plyo ball", "hitting"}

# Faults with fewer than three drills in the library, and the closest ones to borrow from, in order.
RELATED = {
    ("pitching", "fp_to_br_time", "high"): [("max_torso_rot_velo", "low")],
    ("pitching", "trunk_lateral_br", "high"): [("torso_rotation_fp", "high")],
    ("pitching", "trunk_lateral_br", "low"): [("trunk_flexion_br", "low")],
    ("swing", "stride_length", "low"): [("max_pelvis_fwd_velo", "low")],
    ("swing", "stride_angle", "low"): [("torso_rotation_fp", "high")],
    ("swing", "lead_knee_flexion_contact", "high"): [("lead_knee_extension", "low"), ("pelvis_rotation_contact", "low")],
    ("swing", "lead_knee_extension", "low"): [("pelvis_rotation_contact", "low")],
    ("swing", "rear_shoulder_abduction_fp", "low"): [("torso_rotation_load", "high")],
    ("swing", "lead_elbow_flexion_contact", "high"): [("max_hand_speed", "low")],
    ("swing", "max_lead_arm_speed", "low"): [("max_hand_speed", "low")],
}

# What the sources themselves warn about when working on a fault: (text, link).
_LAYBACK = ("Tread Athletics advises against stretching straight into layback to gain more, and says losing layback can be a "
            "sign of injury.", "https://www.youtube.com/watch?v=mBlogIlktXY")
_SEPARATION = ("Tread Athletics warns that forcing the hips open hard to create separation can irritate the lower back.",
               "https://www.youtube.com/watch?v=KHenXJxkm3Q")
_KNEE = ("Driveline does not have hitters lock the front knee on purpose: it straightens when the front hip moves back.",
         "https://www.youtube.com/watch?v=jCLbHRqDKpQ")
NOTES = {
    ("pitching", "max_shoulder_er"): _LAYBACK,
    ("pitching", "hip_shoulder_sep_fp"): _SEPARATION, ("pitching", "max_hip_shoulder_sep"): _SEPARATION,
    ("swing", "lead_knee_extension"): _KNEE, ("swing", "lead_knee_flexion_contact"): _KNEE,
}
EVENT_NAMES = {"fp": "foot plant", "mer": "max layback", "br": "release", "load": "the load", "contact": "contact"}


@lru_cache(maxsize=1)
def library() -> tuple[dict, ...]:
    return tuple(json.loads(LIBRARY.read_text(encoding="utf-8"))["drills"])


def candidates(sport: str, metric: str, direction: str) -> list[dict]:
    """Every library drill for a fault, best match first: the source names this purpose before it was inferred, then
    the drills that are about little else."""
    found = []
    for d in library():
        if d["sport"] not in (sport, "both"):
            continue
        for m in d["metrics"]:
            if m["key"] == metric and m["direction"] == direction:
                found.append(((m["basis"] != "stated", len(d["metrics"]), d["id"]), d, m))
    return [d | {"why": m["why"], "basis": m["basis"], "related": None} for _, d, m in sorted(found, key=lambda x: x[0])]


def pick(options: list[dict], n: int) -> list[dict]:
    """The n best. A purpose the source names always beats an inferred one; within that, a mix: something with a ball
    in hand first, then a different kind of work and the other organisation where there is one."""
    chosen: list[dict] = []
    rest = list(options)
    while rest and len(chosen) < n:
        kinds, orgs = [d["kind"] for d in chosen], [d["org"] for d in chosen]
        best = min(rest, key=lambda d: (d["basis"] != "stated", not chosen and d["kind"] not in WITH_BALL,
                                        kinds.count(d["kind"]) + orgs.count(d["org"])))      # ties: the earlier one
        chosen.append(best)
        rest.remove(best)
    return chosen


def for_fault(sport: str, metric: str, direction: str) -> list[dict]:
    """Three drills for a fault. Where the two sources teach fewer than three for it, the rest come from the closest
    fault they do cover and carry its name in `related`."""
    chosen = pick(candidates(sport, metric, direction), PER_FAULT)
    for near in RELATED.get((sport, metric, direction), []):
        have = {d["id"] for d in chosen}
        extra = pick([d for d in candidates(sport, *near) if d["id"] not in have], PER_FAULT - len(chosen))
        chosen += [d | {"related": SPORTS[sport][near[0]][near[1]]} for d in extra]
    return chosen


def _events_of(metric: str, sport: str) -> list[str]:
    """The events a metric is read at: if one is on the wrong frame, so is the metric."""
    end = "br" if sport == "pitching" else "contact"
    if metric in ("lead_knee_extension", "fp_to_br_time", "fp_to_contact_time"):
        return ["fp", end]
    if metric in ("stride_length", "stride_angle"):
        return ["fp"]
    tail = metric.rsplit("_", 1)[-1]
    return [tail] if tail in EVENT_NAMES else []


def _check(metric: str, sport: str, events: dict, fps: float) -> dict | None:
    """What to confirm on the video before working on this, or None when the events were seen clearly."""
    used = [e for e in _events_of(metric, sport) if events.get(e)]
    guessed = [e for e in used if events[e].get("source") == "estimated"]
    if "fp" in used and events["fp"].get("source") == "auto" and fps < LOW_FPS:
        guessed = ["fp"] + guessed
    if not guessed:
        return None
    names = " and ".join(EVENT_NAMES[e] for e in guessed)
    it = "it" if len(guessed) == 1 else "them"
    return {"events": guessed, "text": f"This is read at {names}, which can be a few frames off in this clip. Check {it} on the "
                                       f"video and correct {it} if needed; this may disappear."}


def faults(sport: str, metrics: list[dict]) -> list[dict]:
    """Metrics on the faulty side of the middle half: the reliable ones first, then low confidence, each group with the
    furthest from typical first."""
    out = []
    for m in metrics:
        p = m.get("percentile")
        if m.get("value") is None or p is None:
            continue
        direction = "low" if p < LOW else "high" if p > HIGH else None
        title = SPORTS[sport].get(m["key"], {}).get(direction)
        if not title:
            continue
        if m["key"] == "stride_angle" and (m["value"] > 0) != (direction == "high"):
            continue                        # "closed" and "open" are the sign, not only the rank
        if sport == "swing" and m["key"] == "torso_rotation_fp" and m["value"] <= 0:
            continue                        # shoulders still closed at landing: less than most, but not opening early
        out.append({"metric": m, "direction": direction, "title": title, "low": m.get("rating") not in ("high", "medium")})
    return sorted(out, key=lambda f: (f["low"], -abs(f["metric"]["percentile"] - 50.0)))


def recommend(sport: str, result: dict) -> dict:
    """The drills report of a finished result ("pitching" or "swing"). Each fault gets its own three drills; a drill
    already given for an earlier fault is then taken out and named in `also` instead."""
    metrics = result.get("metrics", [])
    fps = result.get("video", {}).get("fps_effective") or 240.0
    shown: dict[str, int] = {}
    focus = []
    for f in faults(sport, metrics):
        m = f["metric"]
        chosen = for_fault(sport, m["key"], f["direction"])
        new = [d for d in chosen if d["id"] not in shown]
        also = [{"name": d["name"], "focus": shown[d["id"]] + 1} for d in chosen if d["id"] in shown]
        for d in new:
            shown[d["id"]] = len(focus)
        note = NOTES.get((sport, m["key"]))
        focus.append({
            "metric": m["key"], "title": f["title"], "low_confidence": f["low"],
            "label": m["label"], "unit": m["unit"], "decimals": m.get("decimals", 0), "value": m["value"],
            "percentile": m["percentile"],
            "typical": [m["typical"]["25"], m["typical"]["75"]] if m.get("typical") else None,
            "note": {"text": note[0], "url": note[1]} if note else None,
            "check": _check(m["key"], sport, result.get("events", {}), fps),
            "drills": [{k: v for k, v in d.items() if k not in ("metrics", "evidence", "sport")} for d in new], "also": also,
        })
    return {"focus": focus, "metrics": len(metrics), "measured": sum(1 for m in metrics if m.get("value") is not None)}
