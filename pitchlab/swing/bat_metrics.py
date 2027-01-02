"""Numbers that describe the bat's path. They are computed from a 3D motion of the bat, the same way for a clip and
for Driveline's markers, so the lab swings give both the typical ranges and the error of the video measurement.

Contact values are read at the moment of contact, before the impact slows the barrel. Driveline's published values match
an instant 5.6 ms earlier, when the barrel is still gaining speed (about 2 mph less) and has not turned up as far (about
6 degrees less attack angle). Blast sensors on the same swings read about 2 mph lower than this speed
(they agree to within 1 mph at 6.5 in from the end)."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .bat import MPS_TO_MPH

FT = 0.3048
IN = 0.0254
START_SHARE = 0.20            # the swing starts when the barrel last passes this share of its top speed
PLANE_S = 0.040               # the swing plane is fitted to the sweet spot's last 40 ms
ON_PLANE_M = 3.0 * IN


@dataclass(frozen=True)
class BatMetric:
    key: str
    label: str
    unit: str
    decimals: int
    description: str
    driveline: str | None = None


METRICS: tuple[BatMetric, ...] = (
    BatMetric("bat_speed", "Bat speed", "mph", 1, "Speed of the sweet spot, 6 in from the end of the barrel, as it meets the ball. A Blast sensor reads about 2 mph lower on average.", "bat_speed_mph_contact_x"),
    BatMetric("barrel_end_speed", "Barrel end speed", "mph", 1, "Speed of the very end of the bat at contact: always higher, because it is further from the hands. Do not compare it "
              "with a bat-speed reading."),
    BatMetric("attack_angle", "Attack angle", "deg", 0, "How steeply the sweet spot travels up (+) or down (-) at contact. A pitch comes in "
              "falling 6-10 degrees, so a slightly upward path stays on it longest.", "attack_angle_contact_x"),
    BatMetric("attack_direction", "Attack direction", "deg", 0, "Where the sweet spot is heading at contact, seen from above: + = pull side, - = opposite field."),
    BatMetric("vertical_bat_angle", "Vertical bat angle", "deg", 0, "How far the barrel hangs below the hands at contact (0 = level). Low pitches need more."),
    BatMetric("swing_tilt", "Swing plane tilt", "deg", 0, "Steepness of the plane the barrel moves in over its last 40 ms (0 = flat, like a merry-go-round)."),
    BatMetric("on_plane", "On-plane share", "%", 0, "Share of the swing during which the sweet spot is within 3 in of that plane: how early the barrel gets on line."),
    BatMetric("time_to_contact", "Time to contact", "ms", 0, "From the barrel starting to move for good to contact. Shorter leaves more time to decide."),
    BatMetric("swing_length", "Swing length", "ft", 1, "Distance the end of the barrel travels from the start of the swing to contact."),
    BatMetric("hand_speed", "Peak hand speed", "mph", 1, "Fastest speed of the hands on the bat before contact.", "hand_speed_blast_bat_mph_max_x"),
    BatMetric("bat_turn_speed", "Peak bat rotation speed", "deg/s", 0, "Fastest turning of the bat itself before contact."),
)
KEYS = tuple(m.key for m in METRICS)
BY_KEY = {m.key: m for m in METRICS}


def _norm(v: np.ndarray) -> np.ndarray:
    return np.linalg.norm(v, axis=-1)


def swing_start(path: dict[str, np.ndarray]) -> int:
    """Index of the first sample of the swing proper: after the last moment the barrel was still slow."""
    v = _norm(path["tip_v"])
    slow = np.flatnonzero(v < START_SHARE * v.max())
    return int(slow[-1]) + 1 if slow.size and slow[-1] + 1 < len(v) else 0


def bat_metrics(path: dict[str, np.ndarray]) -> dict[str, float]:
    """`path` runs up to contact: tau (s, contact = 0), sweet, tip, hand_v, sweet_v, tip_v, dir, dir_v."""
    v, e, tau = path["sweet_v"][-1], path["dir"][-1], path["tau"]
    k = swing_start(path)
    plane = path["sweet"][tau >= tau[-1] - PLANE_S]
    _, _, Vt = np.linalg.svd(plane - plane.mean(axis=0))
    n = Vt[2]
    off = np.abs((path["sweet"][k:] - plane.mean(axis=0)) @ n)
    return {
        "bat_speed": float(_norm(v) * MPS_TO_MPH),
        "barrel_end_speed": float(_norm(path["tip_v"][-1]) * MPS_TO_MPH),
        "attack_angle": float(np.degrees(np.arctan2(v[2], np.hypot(v[0], v[1])))),
        "attack_direction": float(np.degrees(np.arctan2(v[1], v[0]))),
        "vertical_bat_angle": float(np.degrees(np.arcsin(np.clip(-e[2], -1, 1)))),
        "swing_tilt": float(np.degrees(np.arccos(np.clip(abs(n[2]), 0, 1)))),
        "on_plane": float(100.0 * np.mean(off <= ON_PLANE_M)),
        "time_to_contact": float(-tau[k] * 1000.0),
        "swing_length": float(np.sum(_norm(np.diff(path["tip"][k:], axis=0))) / FT),
        "hand_speed": float(_norm(path["hand_v"]).max() * MPS_TO_MPH),
        "bat_turn_speed": float(np.degrees(_norm(path["dir_v"]).max())),
    }


def definitions() -> list[dict]:
    return [asdict(m) for m in METRICS]
