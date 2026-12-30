"""Loads the Driveline reference bundle and places a hitter's metrics within it."""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import joblib
import numpy as np

from .config import REFERENCE_DIR
from .events import DEFAULT_CALIBRATION
from .metrics import DEFAULT_HEIGHT_PER_LEG_LENGTH, DEFAULT_HEIGHT_PER_LEG_LENGTH_3D, METRIC_BY_KEY, METRICS

BAT_SPEED_BANDS = ("0-62", "62-66", "66-70", "70-200")


class ReferenceMissing(RuntimeError):
    pass


RATINGS = ("low", "medium", "high")
# Percentile levels stored per condition; a value is ranked by interpolating between them.
QUANTILES = (0.0, 0.5, *range(1, 100), 99.5, 100.0)
PLAUSIBLE_SD = 2.0      # further than this outside the 0.5th-99.5th percentile of the reference is a tracking error


def fps_bucket(fps: float) -> str:
    if fps >= 180:
        return "240"
    if fps >= 90:
        return "120"
    if fps >= 45:
        return "60"
    return "30"


def view_bucket(view: str) -> str:
    """The simulated camera a clip is compared with: in front of the hitter the hands and the stride run along
    the line of sight just as they do from behind."""
    return "side" if view == "side" else "behind"


def bat_speed_band(mph: float | None) -> str | None:
    if mph is None:
        return None
    for b in BAT_SPEED_BANDS:
        lo, hi = (float(x) for x in b.split("-"))
        if lo <= mph < hi:
            return b
    return None


def band_label(band: str) -> str:
    lo, hi = band.split("-")
    if lo == "0":
        return f"under {hi} mph"
    if hi == "200":
        return f"{lo}+ mph"
    return f"{lo}-{hi} mph"


@dataclass
class Reference:
    bundle: dict
    models: dict | None

    @classmethod
    def load(cls, directory: Path = REFERENCE_DIR) -> "Reference":
        path = directory / "reference.json"
        if not path.exists():
            raise ReferenceMissing(f"{path} missing - run scripts/build_reference.py")
        bundle = json.loads(path.read_text(encoding="utf-8"))
        mpath = directory / "models.joblib"
        models = joblib.load(mpath) if mpath.exists() else None
        return cls(bundle=bundle, models=models)

    @cached_property
    def calibration(self) -> dict:
        return {**DEFAULT_CALIBRATION, **self.bundle.get("calibration", {})}

    @property
    def height_per_leg_length(self) -> float:
        return float(self.calibration.get("height_per_leg_length", DEFAULT_HEIGHT_PER_LEG_LENGTH))

    @property
    def height_per_leg_length_3d(self) -> float:
        return float(self.calibration.get("height_per_leg_length_3d", DEFAULT_HEIGHT_PER_LEG_LENGTH_3D))

    def condition(self, fps: float, view: str = "side") -> dict:
        """Distributions, ratings and reliability of the reference swings filmed like this clip: the same view
        and frame rate. Low frame rates flatten speed peaks, so a 30 fps clip ranked among 240 fps swings
        would look slow whoever the hitter is; and from behind, foot plant is found less exactly."""
        return self.bundle["conditions"][view_bucket(view)][fps_bucket(fps)]

    def percentile(self, key: str, raw: float | None, fps: float = 240.0, view: str = "side") -> float | None:
        d = self.condition(fps, view)["distributions"].get(key)
        if raw is None or d is None:
            return None
        q = np.asarray(d["quantiles"])
        # the middle of a run of equal quantiles (times come in whole frames), like a mid-rank
        return float((np.interp(raw, q, QUANTILES) + 100.0 - np.interp(-raw, -q[::-1], 100.0 - np.array(QUANTILES[::-1]))) / 2)

    def implausible(self, key: str, raw: float, fps: float, view: str = "side") -> bool:
        """True for a value no hitter in the reference comes near: a tracking failure, not a trait."""
        d = self.condition(fps, view)["distributions"].get(key)
        if d is None:
            return False
        margin = PLAUSIBLE_SD * d["sd"]
        return not d["quantiles"][1] - margin <= raw <= d["quantiles"][-2] + margin

    def rating(self, key: str, fps: float, view: str = "side") -> str:
        return self.condition(fps, view)["ratings"].get(key, "low")

    def compare(self, raw: dict[str, float | None], fps: float, *, unavailable: dict[str, str],
                bat_speed_mph: float | None = None, level: str | None = None, view: str = "side",
                lower: frozenset[str] = frozenset()) -> list[dict]:
        """One entry per metric with value, percentile, typical ranges and confidence, against the reference
        filmed at the same view and frame rate. The rating of the metrics in `lower` is one level down
        (something about this clip makes them less certain). Values are shown as measured (never rescaled onto
        Driveline's scale), so they agree with the time-series charts."""
        cond = self.condition(fps, view)
        band = bat_speed_band(bat_speed_mph)
        out = []
        for md in METRICS:
            key = md.key
            v = raw.get(key)
            dist = cond["distributions"].get(key, {})
            pct = dist.get("percentiles", {})
            typical = {p: pct[p] for p in ("10", "25", "50", "75", "90")} if pct else None
            band_stats = None
            if band and dist.get("by_bat_speed", {}).get(band):
                b = dist["by_bat_speed"][band]
                band_stats = {"band": band, "label": band_label(band), "n": b["n"], **{p: b[p] for p in ("25", "50", "75")}}
            level_stats = None
            if level and dist.get("by_level", {}).get(level):
                b = dist["by_level"][level]
                level_stats = {"level": level, "n": b["n"], **{p: b[p] for p in ("25", "50", "75")}}
            rel = cond["reliability"].get(key, {})
            mae = rel.get("mae")
            rating = cond["ratings"].get(key, "low")
            if key in lower:
                rating = RATINGS[max(0, RATINGS.index(rating) - 1)]
            out.append({
                "key": key, "label": md.label, "unit": md.unit, "group": md.group,
                "description": md.description, "decimals": md.decimals, "value": v,
                "percentile": self.percentile(key, v, fps, view),
                "typical": typical, "band": band_stats, "level": level_stats,
                "rating": rating if v is not None else None,
                "reliability_r": rel.get("r"), "validity_r": self.bundle["validity"].get(key, {}).get("r"),
                "error_margin": None if mae is None else abs(mae),
                "bat_speed_correlation": self.bundle.get("bat_speed_correlation", {}).get(key),
                "unavailable": unavailable.get(key) if v is None else None,
            })
        return out

    def summary(self) -> dict:
        """What the reference page shows: source, calibration, validation tables, model scores."""
        b = self.bundle
        side = b["conditions"]["side"]
        return {k: b[k] for k in ("version", "built_utc", "source", "simulation", "calibration", "validity",
                                  "models")} | {
            **{k: {f: c[k] for f, c in side.items()} for k in ("reliability", "ratings", "event_error")},
            "metrics": b["metrics"],
            "distributions": {k: {kk: v[kk] for kk in ("n", "mean", "sd", "percentiles", "by_bat_speed", "by_level")}
                              for k, v in b["conditions"]["side"]["240"]["distributions"].items()},
            # the tables above are side-on; from behind some metrics are less reliable
            "behind": {k: {f: c[k] for f, c in b["conditions"]["behind"].items()}
                       for k in ("reliability", "ratings", "event_error")},
            "bat_speed_correlation": b.get("bat_speed_correlation", {}),
        }


_lock = threading.Lock()
_cached: Reference | None = None


def get_reference() -> Reference:
    global _cached
    with _lock:
        if _cached is None:
            _cached = Reference.load()
        return _cached


def metric_label(key: str) -> str:
    return METRIC_BY_KEY[key].label
