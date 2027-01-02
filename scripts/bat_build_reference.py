"""Build the bat's part of the hitting reference from Driveline's hitting data (run scripts/swing_fetch_assets.py first).

    python scripts/bat_build_reference.py [--swings 120] [--workers 6]

Writes to assets/swing/reference/:
  bat_prior.npz        how bats move (mean swing + components), learned from every lab swing
  bat_reference.json   typical ranges of every bat number, and its error when measured from simulated video of hitters
                       the model had not seen, by camera view and frame rate

The simulation projects the lab's bat through a phone camera at a random tripod position, samples it at the frame rate,
and adds what the detector does wrong: noise that grows with the blur, an end read a little long or short, missing
frames and plain mistakes. Picture scale, contact time and camera angle are only roughly known, as in the app. Real
footage is not part of it.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pitchlab.swing import bat as B  # noqa: E402
from pitchlab.swing import bat_metrics as M  # noqa: E402
from pitchlab.swing.bat_track import REFERENCE_FILE  # noqa: E402
from pitchlab.swing.config import DRIVELINE_DIR, REFERENCE_DIR  # noqa: E402

SEED = 20270101
MARKER_SD = 0.006
FOLDS = 5
FPS = (240, 120, 60)
VIEWS = ("side", "behind")
PERCENTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)


def load_swings(directory: Path = DRIVELINE_DIR) -> list[dict]:
    """Marker tracks in the canonical frame (left-handers mirrored), time in seconds from contact."""
    points = ("blast_hand", "sweet_spot", "lwjc", "rwjc")
    lm = pd.read_csv(directory / "landmarks.csv", usecols=["session_swing", "time", "contact_time"] + [f"{p}_{a}" for p in points for a in "xyz"])
    poi = pd.read_csv(directory / "poi_metrics.csv").set_index("session_swing")
    meta = pd.read_csv(directory / "metadata.csv").set_index("session_swing")
    out = []
    for name, g in lm.groupby("session_swing", sort=False):
        g = g.sort_values("time")
        contact = float(g["contact_time"].iloc[0])
        if name not in poi.index or name not in meta.index or not np.isfinite(contact):
            continue
        m = meta.loc[name]
        flip = np.array([1.0, -1.0 if m["hitter_side"] == "L" else 1.0, 1.0])
        p = {q: g[[f"{q}_{a}" for a in "xyz"]].interpolate(limit_direction="both").to_numpy(float) * flip for q in points}
        out.append({"t": np.round(g["time"].to_numpy(float) * 360.0) / 360.0 - contact, "hand": p["blast_hand"], "sweet": p["sweet_spot"],
                    "wrists": (p["lwjc"] + p["rwjc"]) / 2.0, "user": int(m["user"]), "bat_m": float(m["bat_length_in"]) * B.IN,
                    "blast": float(poi.loc[name]["blast_bat_speed_mph_x"]), "poi": {d.driveline: float(poi.loc[name][d.driveline]) for d in M.METRICS if d.driveline}})
    return out


def marker_path(s: dict, prior: B.BatPrior) -> dict[str, np.ndarray]:
    """The lab's own bat up to contact, in the form bat_metrics reads. The markers jitter by several mph from sample to
    sample; the motion model fitted to them (3D, every sample up to contact) keeps the swing and drops the jitter."""
    k = (s["t"] > prior.grid[0]) & (s["t"] <= 1e-4)
    u = s["sweet"] - s["hand"]
    u = u / np.linalg.norm(u, axis=1, keepdims=True)
    zero = np.array([np.interp(B.IMPACT_S, s["t"], c) for c in s["hand"].T])
    c = prior.curve(s["t"][k])[:, :, :6]
    A = c[:, 1:].transpose(0, 2, 1).reshape(-1, len(prior.basis)) / MARKER_SD
    y = (np.hstack([s["hand"] - zero, u])[k] - c[:, 0]).ravel() / MARKER_SD
    z = np.linalg.solve(A.T @ A + np.eye(A.shape[1]), A.T @ y)
    tau = np.append(np.arange(prior.grid[0], -1e-6, 0.002), 0.0)
    return B.sweet_path(prior, z, tau, s["bat_m"])


def simulate(s: dict, fps: float, view: str, rng: np.random.Generator) -> tuple[B.BatObs, B.Camera]:
    """What the detector would report for this swing filmed by a phone."""
    t = np.arange(-0.27 + rng.uniform(0, 1 / fps), 0.07, 1 / fps)
    at = lambda x, q: np.stack([np.interp(q, s["t"], c) for c in x.T], axis=1)      # noqa: E731
    zero = at(s["hand"], np.zeros(1))[0]
    d, height = rng.uniform(2.5, 8.0), rng.uniform(0.6, 1.5)
    cam = B.Camera(np.radians(rng.normal(0, 5)) + (np.pi / 2 if view == "behind" else 0.0),
                   np.arctan2(zero[2] - height, d) * rng.uniform(0, 0.5), np.radians(rng.normal(0, 1)), rng.uniform(900, 1500) / d, 1 / d,
                   960 + rng.uniform(-200, 200), 540 + rng.uniform(-150, 100), False, (960.0, 540.0))
    h = at(s["hand"], t) - zero
    u = at(s["sweet"] - s["hand"], t)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    reach, px, n = s["bat_m"] - B.HAND_FROM_KNOB, cam.scale, len(t)
    tip, low, wrists = cam.project(h + reach * u), cam.project(h + (reach - 0.33) * u), cam.project(at(s["wrists"], t) - zero)
    ax = (tip - low) / np.maximum(np.linalg.norm(tip - low, axis=1, keepdims=True), 1e-6)
    across = np.stack([-ax[:, 1], ax[:, 0]], axis=1)
    blur = np.linalg.norm(np.gradient(tip, t, axis=0), axis=1) / fps * 0.5
    sa, sc = px * 0.018, np.hypot(px * 0.012, blur * 0.12)
    tip = tip + ax * (rng.normal(0, sa, n) + rng.normal(0, 0.009 * px))[:, None] + across * (rng.standard_normal(n) * sc)[:, None]
    low = low + across * (rng.standard_normal(n) * sc)[:, None]
    bad = rng.random(n) < 0.06
    tip[bad] += rng.normal(0, 0.15 * px, (int(bad.sum()), 2))
    low[bad] += rng.normal(0, 0.10 * px, (int(bad.sum()), 2))
    tip[rng.random(n) < 0.08] = np.nan
    wrists = wrists + rng.normal(0, 0.03 * px, wrists.shape) + rng.normal(0, 0.03 * px, 2)
    return B.BatObs(t, tip, np.full(n, 1.3 * sa), 1.3 * sc, low, wrists, np.full(n, 0.06 * px)), cam


_ITEMS: list = []


def _start(items: list) -> None:
    global _ITEMS
    _ITEMS = items


def _one(job: tuple[int, int, str]) -> dict:
    i, fps, view = job
    s, prior, true = _ITEMS[i]
    rng = np.random.default_rng([SEED, i, fps, VIEWS.index(view)])
    obs, cam = simulate(s, fps, view, rng)
    row = {"fps": fps, "view": view}
    f = B.fit(prior, obs, rng.normal(0, 0.012), np.pi / 2 if view == "behind" else 0.0, cam.scale * np.exp(rng.normal(0, 0.10)), False,
              cam.centre, s["bat_m"])
    if f is None:
        return row
    got = M.bat_metrics(f.until_contact())
    return row | {"contact": f.contact_t * 1000} | {f"true_{k}": true[k] for k in M.KEYS} | {f"got_{k}": got[k] for k in M.KEYS}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--swings", type=int, default=120)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    swings = load_swings()
    print(f"{len(swings)} swings")
    tracks = [(s["t"], s["hand"], s["sweet"], s["wrists"]) for s in swings]
    users = [s["user"] for s in swings]
    everyone = B.learn(tracks, users)
    everyone.save(REFERENCE_DIR / B.PRIOR_FILE)

    lab = pd.DataFrame([M.bat_metrics(marker_path(s, everyone)) for s in swings])
    validity = {}
    for m in M.METRICS:
        if m.driveline:
            poi = np.array([s["poi"][m.driveline] for s in swings])
            validity[m.key] = {"driveline": m.driveline, "r": float(np.corrcoef(lab[m.key], poi)[0, 1]), "bias": float((lab[m.key] - poi).mean())}
            print(f"{m.key}: r {validity[m.key]['r']:.3f} with Driveline's own value, bias {validity[m.key]['bias']:.2f}")

    blast = np.array([s["blast"] for s in swings])
    ok = np.isfinite(blast)
    diff = lab["bat_speed"][ok] - blast[ok]
    sensor = {"name": "Blast Motion", "n": int(ok.sum()), "r": float(np.corrcoef(lab["bat_speed"][ok], blast[ok])[0, 1]), "bias": float(diff.mean()), "sd": float(diff.std())}
    print("against the Blast sensors on the same swings:", {k: v if isinstance(v, str) else round(v, 2) for k, v in sensor.items()})

    rng = np.random.default_rng(SEED)
    people = sorted(set(users))
    rng.shuffle(people)
    fold = {u: i % FOLDS for i, u in enumerate(people)}
    priors = [B.learn([x for x, u in zip(tracks, users) if fold[u] != k], [u for u in users if fold[u] != k]) for k in range(FOLDS)]
    ids = rng.choice(len(swings), min(args.swings, len(swings)), replace=False)
    with Pool(args.workers, _start, ([(s, priors[fold[s["user"]]], t) for s, t in zip(swings, lab.to_dict("records"))],)) as pool:
        rows = pd.DataFrame(pool.map(_one, [(int(i), f, v) for v in VIEWS for f in FPS for i in ids], chunksize=4))
    accuracy: dict = {}
    for (view, fps), g in rows.groupby(["view", "fps"], sort=False):
        block = accuracy.setdefault(view, {})[str(fps)] = {"contact_ms": {"median_error": float(g["contact"].abs().median()), "p90_error": float(g["contact"].abs().quantile(0.9))}}
        print(f"{view} {fps} fps: contact {block['contact_ms']['median_error']:.1f} / {block['contact_ms']['p90_error']:.1f} ms")
        for k in M.KEYS:
            e = (g[f"got_{k}"] - g[f"true_{k}"]).dropna()
            block[k] = {"median_error": float(e.abs().median()), "p90_error": float(e.abs().quantile(0.9)), "bias": float(e.mean()),
                        "r": float(g[f"got_{k}"].corr(g[f"true_{k}"]))}
            print(f"   {k:20s} {block[k]['median_error']:7.2f} / {block[k]['p90_error']:7.2f}  bias {block[k]['bias']:7.2f}  r {block[k]['r']:.2f}")
    side = rows[(rows["view"] == "side") & (rows["fps"] == 240)].dropna()
    third = pd.qcut(side["true_bat_speed"], 3, labels=["slow", "middle", "fast"])
    by_speed = {str(k): float((g["got_bat_speed"] - g["true_bat_speed"]).mean()) for k, g in side.groupby(third, observed=True)}
    print("bat speed error by how fast the swing is:", {k: round(v, 2) for k, v in by_speed.items()})
    ref = {"built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed": SEED, "n_swings": len(swings), "n_athletes": len(people),
           "n_simulated": len(ids), "definitions": M.definitions(), "validity": validity, "speed_error_by_speed": by_speed, "sensor": sensor, "accuracy": accuracy,
           "distributions": {k: {str(p): float(np.percentile(lab[k], p)) for p in PERCENTILES} for k in M.KEYS}}
    (REFERENCE_DIR / REFERENCE_FILE).write_text(json.dumps(ref, indent=1), encoding="utf-8")
    print("written to", REFERENCE_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
