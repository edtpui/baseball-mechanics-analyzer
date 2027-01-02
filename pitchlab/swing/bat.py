"""The bat in 3D, from where it is seen in the picture.

One camera sees the bat's direction but not its depth. Three things settle the depth: the bat is rigid and its length
is known; things nearer the lens look bigger; and bats are swung in similar ways. The last is a statistical model of
the bat's motion learned from Driveline's marker data (mean swing plus principal components, as in motion_prior.py):
the hand point and the bat's direction on a time grid around contact. The fit finds the swing, the moment of contact
and the camera that together explain the bat seen in every frame, weighting samples so that a few wrong ones (the ball
leaving the barrel, a sleeve) do not matter. Its covariance gives the uncertainty of every number derived from it.

Frame: the app's canonical one - +x toward the pitcher, +y toward the right-handed batter's box, +z up; left-handed
hitters mirrored. Lengths in metres. The hand point is 6 in from the knob, where Driveline places it, and the sweet
spot 6 in from the end of the barrel.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

IN = 0.0254
HAND_FROM_KNOB = 6.0 * IN
SWEET_FROM_END = 6.0 * IN             # where speed is read; Driveline's marker point is half an inch further in
DEFAULT_BAT_M = 33.0 * IN
MPS_TO_MPH = 2.2369363
GRID_HZ = 240.0
WINDOW = (-0.28, 0.08)
IMPACT_S = 0.5 / 360.0               # the bat hits the ball between Driveline's contact sample and the next
N_COMPONENTS = 34
PRIOR_FILE = "bat_prior.npz"


@dataclass
class BatPrior:
    grid: np.ndarray                 # (G,) seconds from contact; the impact is in it twice, before and after
    mean: np.ndarray                 # (G, 9) hand point relative to where it is at contact (m), bat direction, middle of
                                     # the wrists relative to the hand point (m)
    basis: np.ndarray                # (K, G, 9) scaled so that z ~ N(0, I)
    resid_sd: np.ndarray             # (3,) what the components leave out: hand (m), direction, wrists (m)

    def __post_init__(self):
        """One curve up to the impact and one after it: the barrel loses over a third of its speed within a
        few milliseconds, which a single smooth curve would spread over the frames before."""
        c = np.concatenate([self.mean[None], self.basis]).transpose(1, 0, 2)
        k = int(np.flatnonzero(np.diff(self.grid) <= 0)[0]) + 1
        self.before, self.after = CubicSpline(self.grid[:k], c[:k]), CubicSpline(self.grid[k:], c[k:])

    def curve(self, tau: np.ndarray, nu: int = 0) -> np.ndarray:
        """(T, 1 + K, 9) mean and components, or their derivatives."""
        late = np.asarray(tau) > IMPACT_S
        out = self.before(np.where(late, IMPACT_S, tau), nu)
        if late.any():
            out[late] = self.after(tau[late], nu)
        return out

    def save(self, path: Path) -> None:
        np.savez_compressed(path, grid=self.grid, mean=self.mean.astype(np.float32), basis=self.basis.astype(np.float32),
                            resid_sd=self.resid_sd)

    @classmethod
    def load(cls, path: Path) -> "BatPrior":
        with np.load(path) as d:
            return cls(d["grid"], d["mean"].astype(float), d["basis"].astype(float), d["resid_sd"])


@lru_cache(maxsize=2)
def _cached(path: str, mtime: float) -> BatPrior:
    return BatPrior.load(Path(path))


def load_bat_prior(path: Path) -> BatPrior | None:
    path = Path(path)
    return _cached(str(path), path.stat().st_mtime) if path.exists() else None


def learn(swings: list[tuple[np.ndarray, ...]], groups: list, n_components: int = N_COMPONENTS) -> BatPrior:
    """From (t from contact, hand (T, 3), sweet spot (T, 3), middle of the wrists (T, 3)) in the canonical frame; every athlete counts equally."""
    half = 1.0 / GRID_HZ
    sides = [np.append(np.arange(WINDOW[0], IMPACT_S - half / 2, half), IMPACT_S),
             np.append(IMPACT_S, np.arange(2 * half, WINDOW[1] + 1e-9, half))]
    grid = np.concatenate(sides)
    X, used = [], []
    for (t, h, s, w), g in zip(swings, groups):
        if t[0] > grid[0] or t[-1] < grid[-1]:
            continue
        u = (s - h) / np.linalg.norm(s - h, axis=1, keepdims=True)
        y = np.hstack([h, u, w - h])
        parts = []
        for side, pick in zip(sides, (t <= IMPACT_S, t > IMPACT_S)):
            # the marker data jitters by a few mm; each side of the impact is smoothed on its own
            parts.append(CubicSpline(t[pick], savgol_filter(y[pick], 11, 3, axis=0))(side))
        y = np.concatenate(parts)
        y[:, :3] -= parts[0][-1, :3]
        X.append(y.ravel())
        used.append(g)
    X = np.array(X)
    share = np.array([1.0 / used.count(g) for g in used])
    share /= share.sum()
    mean = share @ X
    _, S, Vt = np.linalg.svd((X - mean) * np.sqrt(share)[:, None], full_matrices=False)
    k = min(n_components, len(S) - 1)
    resid = (X - mean) - (X - mean) @ Vt[:k].T @ Vt[:k]
    var = (share @ resid ** 2).reshape(len(grid), 9)
    return BatPrior(grid, mean.reshape(-1, 9), (Vt[:k] * S[:k, None]).reshape(k, -1, 9),
                    np.sqrt([var[:, :3].mean(), var[:, 3:6].mean(), var[:, 6:].mean()]))


def motion(prior: BatPrior, z: np.ndarray, tau: np.ndarray, nu: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hand point, (not normalised) bat direction and wrists relative to the hand point, or their time derivatives, at `tau` from contact."""
    c = prior.curve(np.asarray(tau, float), nu)
    m = c[:, 0] + np.einsum("tkd,k->td", c[:, 1:], z)
    return m[:, :3], m[:, 3:6], m[:, 6:]


def sweet_path(prior: BatPrior, z: np.ndarray, tau: np.ndarray, bat_m: float) -> dict[str, np.ndarray]:
    """Positions and velocities of the hand point, sweet spot and barrel end at `tau` (s from contact)."""
    tau = np.asarray(tau, float)
    h, u, _ = motion(prior, z, tau)
    dh, du, _ = motion(prior, z, tau, 1)
    n = np.linalg.norm(u, axis=1, keepdims=True)
    e = u / n
    de = (du - e * np.sum(e * du, axis=1, keepdims=True)) / n
    a, b = bat_m - HAND_FROM_KNOB - SWEET_FROM_END, bat_m - HAND_FROM_KNOB
    return {"tau": tau, "hand": h, "dir": e, "sweet": h + a * e, "tip": h + b * e, "knob": h - HAND_FROM_KNOB * e,
            "hand_v": dh, "sweet_v": dh + a * de, "tip_v": dh + b * de, "dir_v": de}


# ------------------------------------------------------------------------------------------- camera
@dataclass
class Camera:
    """Pinhole camera looking at the contact point. `yaw` 0 looks across the plate at the hitter's chest (pitcher on
    the right) for a right-hander; a left-hander, whose motion is stored mirrored (`mirrored`), is seen from there at 180,
    with the pitcher on the left. 90 is from behind for both."""
    yaw: float                       # radians
    pitch: float
    roll: float
    scale: float                     # pixels per metre at the distance of the hands at contact
    inv_d: float                     # 1 / that distance
    cx: float                        # image position of the hands at contact
    cy: float
    mirrored: bool
    centre: tuple[float, float]      # principal point

    def axes(self) -> np.ndarray:
        c, s, m = np.cos(self.yaw), np.sin(self.yaw), -1.0 if self.mirrored else 1.0
        R = np.array([[c, -m * s, 0.0], [0.0, 0.0, -1.0], [s, m * c, 0.0]])        # image right, image down, away
        cp, sp, cr, sr = np.cos(self.pitch), np.sin(self.pitch), np.cos(self.roll), np.sin(self.roll)
        P = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        Q = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
        return Q @ P @ R

    def project(self, X: np.ndarray) -> np.ndarray:
        q = X @ self.axes().T
        k = np.maximum(1.0 + q[..., 2:] * self.inv_d, 0.2)
        pp = np.array(self.centre)
        return pp + (np.array([self.cx, self.cy]) - pp + self.scale * q[..., :2]) / k


# ------------------------------------------------------------------------------------------- fit
@dataclass
class BatObs:
    """What was seen: per frame the barrel's end, a second point further down the bat's axis (only its distance
    across the axis counts) and the middle of the wrists. NaN where missing; SDs in pixels."""
    t: np.ndarray
    tip: np.ndarray
    tip_sd_along: np.ndarray
    tip_sd_across: np.ndarray
    low: np.ndarray
    hands: np.ndarray
    hands_sd: np.ndarray
    axis_from: float = 0.33          # metres from the end to the second point


@dataclass
class BatFit:
    prior: BatPrior
    z: np.ndarray
    contact_t: float
    tempo: float
    camera: Camera
    bat_m: float
    cov: np.ndarray                  # of (z, log tempo, contact, ...) in the order of `_pack`
    rms_px: float
    used: np.ndarray                 # (K,) frames whose bat agreed with the fit
    x: np.ndarray
    cost: float = 0.0

    def path(self, t: np.ndarray) -> dict[str, np.ndarray]:
        """Motion at clip times `t`, velocities in m/s of real time."""
        p = sweet_path(self.prior, self.z, (np.asarray(t, float) - self.contact_t) * self.tempo, self.bat_m)
        return {k: v * self.tempo if k.endswith("_v") else v for k, v in p.items()}

    def until_contact(self, seconds: float = -WINDOW[0], hz: float = 500.0) -> dict[str, np.ndarray]:
        """Motion up to the moment of contact, `tau` in seconds of real time. The bat has not slowed down yet there."""
        tau = np.arange(-seconds / self.tempo, 0.0, 1.0 / hz)
        tau = np.append(tau[tau < -1e-6], 0.0)
        tau = tau[tau * self.tempo >= self.prior.grid[0]]
        return self.path(self.contact_t + tau) | {"tau": tau}

    def inside(self, t: np.ndarray) -> np.ndarray:
        tau = (np.asarray(t, float) - self.contact_t) * self.tempo
        return (tau >= self.prior.grid[0]) & (tau <= self.prior.grid[-1])

    def samples(self, n: int, seed: int = 0) -> list["BatFit"]:
        """Equally believable alternatives to the best fit, for the uncertainty of anything computed from it."""
        rng = np.random.default_rng(seed)
        w, V = np.linalg.eigh((self.cov + self.cov.T) / 2.0)        # rounding can leave it a hair from positive definite
        L = V * np.sqrt(np.maximum(w, 0.0))
        out = []
        for _ in range(n):
            x = self.x + L @ rng.standard_normal(len(self.x))
            z, tempo, ct, cam = _unpack(x, len(self.z), self.camera.mirrored, self.camera.centre)
            out.append(BatFit(self.prior, z, ct, tempo, cam, self.bat_m, self.cov, self.rms_px, self.used, x))
        return out


TEMPO_SD = 0.10
PITCH_SD, ROLL_SD = np.radians(5.0), np.radians(1.5)
INV_D_MEAN, INV_D_SD = 0.21, 0.07         # 1 / distance: about 2.5 to 8 m
SCALE_SD = 0.12                          # of the log scale known from the hitter's height; the bat itself fixes it better


def _unpack(x, k, mirrored, centre):
    z = x[:k]
    lt, ct, yaw, pitch, roll, ls, inv_d, cx, cy = x[k:]
    return z, float(np.exp(lt)), float(ct), Camera(float(yaw), float(pitch), float(roll), float(np.exp(ls)), float(np.clip(inv_d, 0.02, 0.6)),
                                                 float(cx) * 100.0, float(cy) * 100.0, mirrored, centre)


def fit(prior: BatPrior, obs: BatObs, contact_guess: float, yaw_guess: float, scale: float, mirrored: bool,
        centre: tuple[float, float], bat_m: float = DEFAULT_BAT_M, contact_sd: float = 0.03, yaw_sd: float = np.radians(8.0),
        scale_sd: float = SCALE_SD) -> BatFit | None:
    """Most likely swing and camera for the bat seen in the clip, or None when too little of it was seen."""
    K = len(prior.basis)
    reach = bat_m - HAND_FROM_KNOB
    seen = np.isfinite(obs.tip).all(axis=1)
    if seen.sum() < 6:
        return None

    def residuals(x, robust=True):
        z, tempo, ct, cam = _unpack(x, K, mirrored, centre)
        tau = (obs.t - ct) * tempo
        ok = (tau >= prior.grid[0]) & (tau <= prior.grid[-1])
        h, u, w = motion(prior, z, np.clip(tau, prior.grid[0], prior.grid[-1]))
        u = u / np.linalg.norm(u, axis=1, keepdims=True)
        tip, low, hand = cam.project(h + reach * u), cam.project(h + (reach - obs.axis_from) * u), cam.project(h + w)
        d = tip - low
        n = np.linalg.norm(d, axis=1, keepdims=True)
        d = d / np.maximum(n, 1e-6)
        p = np.stack([-d[:, 1], d[:, 0]], axis=1)
        e = obs.tip - tip
        sl = np.hypot(obs.tip_sd_along, prior.resid_sd[1] * cam.scale * 0.5)
        sc = np.hypot(obs.tip_sd_across, prior.resid_sd[1] * cam.scale * 0.5)
        along, across = np.sum(e * d, axis=1) / sl, np.sum(e * p, axis=1) / sc
        el = obs.low - low
        low_r = np.sum(el * p, axis=1) / sc
        eh = (obs.hands - hand) / obs.hands_sd[:, None]
        r = np.stack([along, across, low_r, eh[:, 0], eh[:, 1]], axis=1)
        r = np.where(np.isfinite(r), r, 0.0)
        miss = np.where(ok, 1.0, 0.0)
        r = r * miss[:, None]
        # a frame outside the modelled window costs more than any poor one, so the window cannot slide off the swing
        gap = np.where(ok | ~seen, 0.0, 5.0)
        if robust:                         # Student-t on each frame's bat as a whole, and on each hand position
            q = np.sqrt(np.sum(r[:, :3] ** 2, axis=1))
            g = np.sqrt(4.0 * np.log1p(q ** 2 / 4.0)) / np.maximum(q, 1e-9)
            r[:, :3] *= np.where(q > 1e-9, g, 1.0)[:, None]
            qh = np.sqrt(np.sum(r[:, 3:] ** 2, axis=1))
            g = np.sqrt(4.0 * np.log1p(qh ** 2 / 4.0)) / np.maximum(qh, 1e-9)
            r[:, 3:] *= np.where(qh > 1e-9, g, 1.0)[:, None]
        pri = np.concatenate([z, [x[K] / TEMPO_SD, (ct - contact_guess) / contact_sd, (x[K + 2] - yaw_guess) / yaw_sd,
                                  x[K + 3] / PITCH_SD, x[K + 4] / ROLL_SD, (x[K + 5] - np.log(scale)) / scale_sd,
                                  (x[K + 6] - INV_D_MEAN) / INV_D_SD]])
        return np.concatenate([(r * weight[:, None]).ravel(), gap, pri])

    # neighbouring frames share their errors: many frames must not make the answer look certain
    dt = float(np.median(np.diff(obs.t)))
    weight = np.full(len(obs.t), np.sqrt(min(1.0, dt * 120.0)))
    best = None
    near = np.nanmedian(obs.hands[np.abs(obs.t - contact_guess) < 0.04], axis=0) if np.any(np.abs(obs.t - contact_guess) < 0.04) else np.nanmedian(obs.hands, axis=0)
    for shift in (-0.03, 0.0, 0.03):
        x0 = np.concatenate([np.zeros(K), [0.0, contact_guess + shift, yaw_guess, 0.0, 0.0, np.log(scale), INV_D_MEAN, near[0] / 100.0, near[1] / 100.0]])
        s = least_squares(residuals, x0, x_scale=np.concatenate([np.ones(K), [0.1, 0.01, 0.1, 0.05, 0.02, 0.05, 0.05, 0.1, 0.1]]), max_nfev=25)
        if best is None or s.cost < best.cost:
            best = s
    s = least_squares(residuals, best.x, x_scale="jac", max_nfev=40)
    cov = np.linalg.inv(s.jac.T @ s.jac + 1e-9 * np.eye(len(s.x)))
    z, tempo, ct, cam = _unpack(s.x, K, mirrored, centre)
    f = BatFit(prior, z, ct, tempo, cam, bat_m, cov, np.inf, np.zeros(len(obs.t), bool), s.x, float(s.cost))
    miss = np.linalg.norm(obs.tip - cam.project(f.path(obs.t)["tip"]), axis=1)
    inside = f.inside(obs.t) & seen
    f.rms_px = float(np.median(miss[inside])) if inside.any() else np.inf
    f.used = inside & (miss < np.maximum(4.0 * obs.tip_sd_across, 0.10 * cam.scale))
    return f
