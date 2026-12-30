"""Biomechanical motion prior: what a delivery (or swing) looks like, learned from motion-capture data.

At low frame rates the fastest limbs smear out and the pose model either drops them or, worse, puts them
somewhere else with high confidence. A straight line across such a gap is wrong: between layback and release
the hand travels a tight arc. This module fills the gap with the way real athletes move instead.

Model. Every lab trial is a pelvis-centred 12-joint skeleton in leg lengths, on a fixed time grid around the
key event (release / contact). The trials are reduced to a mean motion plus a few dozen principal components,
so one motion is `mean + basis @ z` with z ~ N(0, I). A camera sees a yaw-rotated, scaled projection of it.
The image positions of all the joints that WERE tracked - legs, trunk, glove side, and the throwing arm on both
sides of the gap - are linear in z, which gives the most likely complete motion in closed form, and its
uncertainty. The time of the key event and the camera direction are found by maximising the same likelihood.

Outliers. Observations are weighted with a Student-t likelihood, so a wrist that is confidently on the wrong
limb is recognised by its distance from any motion a body could be making and is dropped, whatever the pose
model's own confidence says. With several candidate positions per joint (several pose passes, or left/right
exchanged) the one that agrees with the motion is used.

Measured samples are never moved. Reconstructed samples follow the prior plus the athlete's own deviation
from it at the neighbouring measured samples, and are always reported as reconstructed.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

GRID_HZ = 120.0
N_COMPONENTS = 40
SEARCH_COMPONENTS = 12
NU = 3.0                    # Student-t degrees of freedom of the observation noise
OUTLIER_SIGMA = 4.0         # a sample further than this many predictive SDs from the motion is not that joint
RESIDUAL_TAU_S = 0.045      # how quickly the athlete's own deviation from the prior fades away from a measured sample
MIN_TRAVEL = 0.45           # leg lengths some joint must travel relative to the pelvis for a stretch to be searched
MIN_OBSERVED = 60           # joint samples needed before the prior is trusted at all
MAX_FIT_RMS = 0.12          # leg lengths; a worse typical misfit means the clip is not the modelled motion
# Joint order shared by the pitching and hitting skeletons: two arms (shoulder, elbow, wrist), then two legs.
OPPOSITE = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
LIMB_JOINTS = (1, 2, 4, 5, 7, 8, 10, 11)
LIMB_GROUPS = ([0, 3], [1, 2, 4, 5], [6, 7, 8, 9, 10, 11])
STOLEN_RATIO = 0.5          # a sample this much closer to the opposite limb's place belongs to that limb
# Deliveries differ in tempo: the lab motion played at these speeds, with a log-normal prior around 1
TEMPOS = (0.55, 0.65, 0.75, 0.87, 1.0, 1.15)
TEMPO_LOG_SD = 0.15
TEMPO_MARGIN = 15.0         # log-likelihood by which another tempo must beat normal speed
YAWS_DEG = np.arange(-180.0, 180.0, 15.0)

# Cost of leaving a tracked sample outside the prior's window, so that sliding the window off the clip is never
# cheaper than explaining it: the cost of a sample about 2.5 SD out at the usual noise level.
_MISS_COST = 0.5 * (NU + 2) * float(np.log1p(6.0 / NU)) + 2 * float(np.log(0.06))


@dataclass
class MotionPrior:
    grid: np.ndarray                 # (G,) seconds from the key event
    mean: np.ndarray                 # (G, 12, 3) leg lengths, pelvis-centred, right-hander-normalised lab frame
    basis: np.ndarray                # (K, G, 12, 3) components scaled so that z ~ N(0, I)
    resid_sd: np.ndarray             # (12,) SD of what the components leave out

    def save(self, path: Path) -> None:
        np.savez_compressed(path, grid=self.grid, mean=self.mean.astype(np.float32),
                            basis=self.basis.astype(np.float32), resid_sd=self.resid_sd)

    @classmethod
    def load(cls, path: Path) -> "MotionPrior":
        with np.load(path) as d:
            return cls(d["grid"], d["mean"].astype(float), d["basis"].astype(float), d["resid_sd"])

    def at(self, tau: np.ndarray, n_components: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(inside, mean, basis) interpolated at times `tau` from the key event. The leading `n_components`
        (most of the variation between athletes) are enough while searching."""
        basis = self.basis[:n_components]
        inside = (tau >= self.grid[0]) & (tau <= self.grid[-1])
        x = np.clip((tau - self.grid[0]) * GRID_HZ, 0, len(self.grid) - 1.000001)
        i = x.astype(int)
        w = (x - i)
        m = self.mean[i] * (1 - w)[:, None, None] + self.mean[i + 1] * w[:, None, None]
        b = basis[:, i] * (1 - w)[None, :, None, None] + basis[:, i + 1] * w[None, :, None, None]
        return inside, m, b


@lru_cache(maxsize=4)
def _load_cached(path: str, mtime: float) -> MotionPrior:
    return MotionPrior.load(Path(path))


def load_prior(path: Path) -> MotionPrior | None:
    """The prior stored in the reference bundle, or None when it has not been built."""
    path = Path(path)
    return _load_cached(str(path), path.stat().st_mtime) if path.exists() else None


def learn_prior(motions: list[tuple[np.ndarray, np.ndarray]], hips: tuple[int, int], leg_length,
                window: tuple[float, float], groups: list | None = None,
                n_components: int = N_COMPONENTS) -> MotionPrior:
    """Learn from (t from the key event, (T, 12, 3) lab positions) pairs that cover `window`. With `groups`
    (athletes) every athlete counts equally, however many trials they have."""
    grid = np.arange(window[0], window[1] + 1e-9, 1.0 / GRID_HZ)
    rows, used = [], []
    for k, (t, pos) in enumerate(motions):
        if t[0] > grid[0] or t[-1] < grid[-1] or not np.isfinite(pos).all():
            continue
        p = (pos - (pos[:, hips[0]] + pos[:, hips[1]])[:, None] / 2.0) / leg_length(pos)
        rows.append(np.stack([np.interp(grid, t, c) for c in p.reshape(len(t), -1).T], axis=1).ravel())
        used.append(groups[k] if groups is not None else k)
    if len(rows) < 20:
        raise ValueError("too few complete trials to learn a motion prior")
    X = np.array(rows)
    count = {g: used.count(g) for g in set(used)}
    w = np.array([1.0 / count[g] for g in used])
    w /= w.sum()
    mean = w @ X
    U, S, Vt = np.linalg.svd((X - mean) * np.sqrt(w)[:, None], full_matrices=False)
    k = min(n_components, len(S) - 1)
    basis = Vt[:k] * S[:k, None]
    resid = (X - mean) - ((X - mean) @ Vt[:k].T) @ Vt[:k]
    sd = np.sqrt((w @ resid ** 2).reshape(len(grid), 12, 3).mean(axis=(0, 2)))
    shape = (len(grid), 12, 3)
    return MotionPrior(grid, mean.reshape(shape), basis.reshape((k,) + shape), np.maximum(sd, 0.005))


def camera_matrix(yaw_deg: float, mirrored: bool) -> np.ndarray:
    """(2, 3) projection of the canonical lab frame (x home, y left, z up) onto the image (x right, y down) of a
    level camera. Yaw 0 looks across the mound from the arm side of a right-hander (home on the right), 90 from
    behind. `mirrored` is for left-handers, whose motion is stored mirrored: for them the arm side is yaw 180
    (home on the left), and 90 is still behind. See `off_arm_side`."""
    a = np.radians(yaw_deg)
    m = -1.0 if mirrored else 1.0
    return np.array([[np.cos(a), -m * np.sin(a), 0.0], [0.0, 0.0, -1.0]])


def off_arm_side(yaw_deg: float, mirrored: bool) -> float:
    """Degrees between the camera and a square view from the athlete's arm side (hitters: from the open side)."""
    return abs((yaw_deg - (180.0 if mirrored else 0.0) + 180.0) % 360.0 - 180.0)


def camera_depth(yaw_deg: float, mirrored: bool) -> np.ndarray:
    """(3,) unit vector of the canonical frame pointing away from the camera (see camera_matrix)."""
    a = np.radians(yaw_deg)
    m = -1.0 if mirrored else 1.0
    return np.array([np.sin(a), m * np.cos(a), 0.0])


@dataclass
class Fit:
    event_t: float                   # time of the key event (release / contact) on the clip's clock
    yaw_deg: float
    tempo: float                     # speed of the motion relative to the lab athletes
    mirrored: bool
    z: np.ndarray
    cov: np.ndarray
    rms: float                       # typical (median) image misfit of the accepted samples, leg lengths
    inside: np.ndarray               # (T,) samples covered by the prior's time window
    pred: np.ndarray                 # (T, 12, 2) predicted image positions relative to the pelvis, leg lengths
    pred_sd: np.ndarray              # (T, 12) their uncertainty (posterior + what the components leave out)
    pred3: np.ndarray                # (T, 12, 3) predicted canonical positions, leg lengths
    observed: np.ndarray             # (T, 12, 2) the candidate chosen for each sample (NaN: none believable)
    choice: np.ndarray               # (T, 12) index of that candidate, -1 for none
    event_sd: float = field(default=float("nan"))
    cost: float = field(default=float("inf"))       # negative log likelihood ratio against a body holding still; lower is better

    @property
    def reliable(self) -> bool:
        return bool(np.isfinite(self.rms) and self.rms <= MAX_FIT_RMS and self.cost < 0)


def _solve(A: np.ndarray, r: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Posterior mean and covariance of z for observations r = A z + noise with precisions w."""
    Aw = A * w[:, None]
    H = Aw.T @ A + np.eye(A.shape[1])
    cov = np.linalg.inv(H)
    return cov @ (Aw.T @ r), cov


def _assign(cands: np.ndarray, sd: np.ndarray, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pick one candidate per frame for each limb group as a whole, so the two arms of a frame always come from
    one pose pass with one left/right labelling (choosing joint by joint would let a single image point serve as
    both hands). Returns (T, 12) candidate index, squared distance in SDs (inf where missing) and SD.

    A limb sample that lies where the OTHER limb should be, not where its own should, is treated as missing:
    when a hand blurs, the pose model often puts both wrists on the hand that is still sharp."""
    with np.errstate(invalid="ignore", over="ignore"):
        d = np.linalg.norm(cands - pred[None], axis=-1)
        other = np.linalg.norm(cands - pred[None][:, :, OPPOSITE], axis=-1)
        stolen = np.zeros(d.shape, dtype=bool)
        limb = list(LIMB_JOINTS)
        stolen[..., limb] = (other < STOLEN_RATIO * d)[..., limb] & (d > 2 * sd)[..., limb]
        d2 = (d / sd) ** 2
    d2 = np.where(np.isfinite(d2) & ~stolen, d2, np.inf)
    cost = np.where(np.isfinite(d2), np.minimum(0.5 * (NU + 2) * np.log1p(np.where(np.isfinite(d2), d2, 0) / NU)
                                                + 2 * np.log(sd), _MISS_COST), _MISS_COST)
    pick = np.empty(d2.shape[1:], dtype=int)
    for group in LIMB_GROUPS:
        pick[:, group] = np.argmin(cost[:, :, group].sum(axis=-1), axis=0)[:, None]
    take = lambda x: np.take_along_axis(x, pick[None], 0)[0]           # noqa: E731
    return pick, take(d2), take(sd)


def _fit_at(prior: MotionPrior, t: np.ndarray, cands: np.ndarray, sd: np.ndarray, event_t: float, P: np.ndarray,
            iters: int, n_components: int | None = None, tempo: float = 1.0):
    """Robust MAP fit for one event time and camera. `cands` is (C, T, 12, 2); `sd` (C, T, 12)."""
    inside, m, b = prior.at((t - event_t) * tempo, n_components)
    if np.isfinite(cands[:, inside]).all(axis=-1).any(axis=0).sum() < MIN_OBSERVED:
        return None
    m2 = m[inside] @ P.T                                               # (T, 12, 2)
    b2 = b[:, inside] @ P.T                                            # (K, T, 12, 2)
    C, S = cands[:, inside], sd[:, inside]
    z, cov = np.zeros(b2.shape[0]), np.eye(b2.shape[0])
    for _ in range(iters):
        pred = m2 + np.tensordot(z, b2, axes=1)
        pick, d2, sp = _assign(C, S, pred)
        ok = np.isfinite(d2)
        obs = np.take_along_axis(C, pick[None, :, :, None], 0)[0][ok]
        w = (NU + 2) / (NU + d2[ok]) / sp[ok] ** 2
        z, cov = _solve(b2[:, ok].transpose(1, 2, 0).reshape(-1, b2.shape[0]), (obs - m2[ok]).ravel(), np.repeat(w, 2))
    _, d2, sp = _assign(C, S, m2 + np.tensordot(z, b2, axes=1))
    ok = np.isfinite(d2)
    nll = np.sum(0.5 * (NU + 2) * np.log1p(d2[ok] / NU) + 2 * np.log(sp[ok])) + 0.5 * z @ z \
        + 0.5 * (np.log(tempo) / TEMPO_LOG_SD) ** 2
    return nll, int(ok.sum()), z, cov


def _still_cost(cands: np.ndarray, sd: np.ndarray) -> float:
    """Cost of the same samples under "the body holds one pose": every joint at its median place. A motion only
    counts as recognised by what it explains beyond this. Without the comparison, an athlete standing in clear
    view before a blurred delivery is explained better than the delivery itself."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pose = np.nanmedian(cands[0], axis=0)
    _, d2, s = _assign(cands, sd, np.broadcast_to(np.where(np.isfinite(pose), pose, np.inf), cands.shape[1:]))
    ok = np.isfinite(d2)
    any_seen = np.isfinite(cands).all(axis=-1).any(axis=0)
    each = np.minimum(0.5 * (NU + 2) * np.log1p(np.where(ok, d2, 0.0) / NU) + 2 * np.log(s), _MISS_COST)
    return float(np.where(ok, each, _MISS_COST)[any_seen].sum())


def locate(prior: MotionPrior, t: np.ndarray, cands: np.ndarray, sd: np.ndarray, mirrored: bool,
           around: tuple[float, float] | None = None) -> tuple[float | None, float, float]:
    """Rough time of the key event anywhere in the clip (or within `around`), its score (lower is better) and the
    camera yaw: the stretch the modelled motion explains best compared with a body holding still. It says where to
    look, not whether the motion is there; `Fit.reliable` does. Works when the fastest-hand rule does not, because
    the hand is exactly what gets lost."""
    step = max(1, int(round(1.0 / float(np.median(np.diff(t))) / 40.0)))
    tt, cc, ss = t[::step], cands[:, ::step], np.sqrt(sd[:, ::step] ** 2 + prior.resid_sd ** 2)
    seen_any = np.isfinite(cc).all(axis=-1).any(axis=0)
    scores: dict[float, tuple[float, float]] = {}

    def score(ev: float) -> None:
        ev = round(ev, 4)
        if ev in scores:
            return
        inside = (tt >= ev + prior.grid[0]) & (tt <= ev + prior.grid[-1])
        seen = int(seen_any[inside].sum())
        scores[ev] = (np.inf, 0.0)
        if seen < MIN_OBSERVED:
            return
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            travel = np.nanpercentile(cc[0][inside], 95, axis=0) - np.nanpercentile(cc[0][inside], 5, axis=0)
        if np.nanmax(travel, initial=0.0) < MIN_TRAVEL:
            return                                  # standing still: nothing to recognise, and quick to skip
        still = _still_cost(cc[:, inside], ss[:, inside])
        for yaw in YAWS_DEG[::2]:
            res = _fit_at(prior, tt, cc, ss, ev, camera_matrix(yaw, mirrored), 2, SEARCH_COMPONENTS)
            if res is not None:
                gain = res[0] + (seen - res[1]) * _MISS_COST - still
                if gain < scores[ev][0]:
                    scores[ev] = (gain, float(yaw))

    lo, hi = (t[0] + 0.1, t[-1] + 0.10) if around is None else around
    with threadpool_limits(1):                      # many small matrices: BLAS threads only get in each other's way
        for ev in np.arange(lo, hi + 1e-9, 0.10):
            score(ev)
        for ev in sorted(scores, key=lambda e: scores[e][0])[:3]:
            score(ev - 0.05)
            score(ev + 0.05)
    ev = min(scores, key=lambda e: scores[e][0])
    return (ev, *scores[ev]) if np.isfinite(scores[ev][0]) else (None, float("inf"), 0.0)


def fit(prior: MotionPrior, t: np.ndarray, cands: np.ndarray, sd: np.ndarray, mirrored: bool,
        event_guess: float | None = None, search_s: float = 0.3) -> Fit | None:
    """Fit the prior to image tracks. `cands`: (C, T, 12, 2) candidate positions relative to the pelvis, in leg
    lengths, NaN where missing; `sd`: (C, T, 12) their noise SD. The event is searched within `search_s` of
    `event_guess`, or over the whole clip without one. None when too little was tracked."""
    around = None if event_guess is None else (event_guess - search_s, event_guess + search_s)
    ev, _, yaw = locate(prior, t, cands, sd, mirrored, around)
    if ev is None:
        return None
    with threadpool_limits(1):
        return _refine(prior, t, cands, sd, mirrored, ev, yaw)


def _refine(prior: MotionPrior, t: np.ndarray, cands: np.ndarray, sd: np.ndarray, mirrored: bool, ev: float,
            yaw: float) -> Fit | None:
    """Exact event time, camera yaw, tempo and motion from a rough start."""
    margin = 0.15
    near = (t >= ev - margin + prior.grid[0] / TEMPOS[0]) & (t <= ev + margin + prior.grid[-1] / TEMPOS[0])
    if near.sum() < 8:
        return None
    tn, cn, sn = t[near], cands[:, near], np.sqrt(sd[:, near] ** 2 + prior.resid_sd[None, None] ** 2)
    # neighbouring frames of a high-speed clip carry the same information: search on at most ~120 Hz
    step = max(1, int(round(1.0 / float(np.median(np.diff(tn))) / GRID_HZ)))
    tn, cn, sn = tn[::step], cn[:, ::step], sn[:, ::step]
    n_max = max(int(np.isfinite(cn).all(-1).any(0).sum()), 1)

    def cost(ev: float, yaw: float, tempo: float, iters: int, k: int | None = None, sel=slice(None), n_all: int = n_max):
        r = _fit_at(prior, tn[sel], cn[:, sel], sn[:, sel], ev, camera_matrix(yaw, mirrored), iters, k, tempo)
        if r is None:
            return np.inf, None
        nll, n, z, cov = r
        return nll + (n_all - n) * _MISS_COST, (z, cov)

    def descend(best: tuple, tempo: float) -> tuple:
        for dt, dy in ((0.0125, 7.5), (0.006, 4.0), (0.003, 2.0)):
            for _ in range(4):                  # walk downhill until this step size stops helping
                before, e0, y0 = best
                for e1 in (e0 - dt, e0, e0 + dt):
                    for y1 in (y0 - dy, y0, y0 + dy):
                        if (e1, y1) != (e0, y0):
                            c, _ = cost(e1, y1, tempo, 6)
                            if c < best[0]:
                                best = (c, e1, y1)
                if best[0] >= before:
                    break
        return best

    best = (np.inf, ev, yaw)
    for e in ev + np.arange(-0.10, 0.1001, 0.025):
        for y in yaw + np.array([-30.0, -15.0, 0.0, 15.0, 30.0]):
            c, _ = cost(e, y, 1.0, 3, SEARCH_COMPONENTS)
            if c < best[0]:
                best = (c, e, y)
    if not np.isfinite(best[0]):
        return None
    _, ev, yaw = descend((cost(best[1], best[2], 1.0, 6)[0], best[1], best[2]), 1.0)

    # Tempo, compared on the same frames for all: a slower motion covers more of the clip, and explaining more
    # frames is not explaining them better. Normal speed stands unless another is clearly better.
    core = (tn >= ev + prior.grid[0] / TEMPOS[-1]) & (tn <= ev + prior.grid[-1] / TEMPOS[-1])
    n_core = int(np.isfinite(cn[:, core]).all(-1).any(0).sum())
    trials = {}
    for r in TEMPOS:
        trials[r] = min((cost(e, yaw, r, 6, None, core, n_core)[0], e) for e in ev + np.arange(-0.08, 0.0801, 0.02))
    tempo = min(trials, key=lambda r: trials[r][0])
    if trials[tempo][0] > trials[1.0][0] - TEMPO_MARGIN:
        tempo = 1.0
    if tempo != 1.0:
        e = trials[tempo][1]
        _, ev, yaw = descend((cost(e, yaw, tempo, 6)[0], e, yaw), tempo)
    final, (z, cov) = cost(ev, yaw, tempo, 15)

    # curvature of the cost along the event time -> how well the timing is determined
    c0, cm, cp = (cost(ev + d, yaw, tempo, 8)[0] for d in (0.0, -0.01, 0.01))
    curv = (cm + cp - 2 * c0) / 0.01 ** 2
    event_sd = float(1.0 / np.sqrt(curv)) if np.isfinite(curv) and curv > 0 else float("nan")

    covered = ((tn - ev) * tempo >= prior.grid[0]) & ((tn - ev) * tempo <= prior.grid[-1])
    still = _still_cost(cn[:, covered], sn[:, covered])
    n_in = int(np.isfinite(cn[:, covered]).all(-1).any(0).sum())

    P = camera_matrix(yaw, mirrored)
    inside, m, b = prior.at((t - ev) * tempo)
    pred3 = m + np.tensordot(z, b, axes=1)
    pred = pred3 @ P.T
    b2 = b @ P.T
    var = np.einsum("ktjc,kl,ltjc->tj", b2, cov, b2, optimize=True) / 2.0
    pred_sd = np.sqrt(var + prior.resid_sd[None] ** 2)
    pred[~inside] = np.nan
    pred3[~inside] = np.nan

    tol = np.sqrt(sd ** 2 + pred_sd[None] ** 2)
    with np.errstate(invalid="ignore"):
        dist = np.linalg.norm(cands - pred[None], axis=-1) / tol
    dist = np.where(np.isfinite(dist), dist, np.inf)
    choice, d2, _ = _assign(cands, np.broadcast_to(np.sqrt(sd ** 2 + prior.resid_sd ** 2), sd.shape),
                            np.where(np.isfinite(pred), pred, np.inf))
    ok = (np.take_along_axis(dist, choice[None], 0)[0] <= OUTLIER_SIGMA) & np.isfinite(d2)
    observed = np.take_along_axis(cands, choice[None, :, :, None], 0)[0].copy()
    observed[~ok] = np.nan
    choice = np.where(ok, choice, -1)
    miss = np.linalg.norm(observed - pred, axis=-1)
    rms = float(np.median(miss[np.isfinite(miss)])) if np.isfinite(miss).sum() >= MIN_OBSERVED else float("inf")
    return Fit(event_t=float(ev), yaw_deg=float(yaw), tempo=float(tempo), mirrored=mirrored, z=z, cov=cov, rms=rms, inside=inside,
               pred=pred, pred_sd=pred_sd, pred3=pred3, observed=observed, choice=choice, event_sd=event_sd,
               cost=float(final - n_max * _MISS_COST - (still - n_in * _MISS_COST)))


def carry_residual(t: np.ndarray, measured: np.ndarray, pred: np.ndarray, noise_sd: float = 0.02,
                   prior_sd: float = 0.08, tau_s: float = RESIDUAL_TAU_S) -> np.ndarray:
    """Prediction for one joint (T, D) corrected by the athlete's own deviation from it at the measured samples
    (Gaussian-process regression of the residual): continuous with the measurements at the edges of a gap,
    returning to the prior in the middle of a long one."""
    out = np.array(pred, dtype=float, copy=True)
    want = np.isfinite(pred).all(axis=-1)
    have = np.isfinite(measured).all(axis=-1) & want
    if not have.any():
        return out
    th, tw = t[have], t[want]

    def k(a, b):
        r = np.abs(a[:, None] - b[None]) / tau_s
        return prior_sd ** 2 * (1 + np.sqrt(3) * r) * np.exp(-np.sqrt(3) * r)      # Matern 3/2

    K = k(th, th) + noise_sd ** 2 * np.eye(len(th))
    out[want] += k(tw, th) @ np.linalg.solve(K, (measured - pred)[have])
    return out
