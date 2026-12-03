"""Automatic camera alignment: coarse yaw/pitch search -> multi-start robust refinement -> uncertainty and candidates.

Stages (docs/ALIGNMENT.md): 1 yaw,pitch | 2 +roll | 3 +focal length | 4 (optional, regularised) +observer height, principal point, k1.
Latitude/longitude are never optimised. Free parameters beyond stage 1 carry Gaussian priors so interdependent parameters
cannot absorb every residual (over-fitting guard); the priors are part of the result.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import least_squares

from ..projection import Attitude, BrownConrady, Camera, Intrinsics
from .skyline_matching import Points, SkylineModel, residuals_px, robust_rho, yaw_scan_cost

PARAM_NAMES = ["yaw", "pitch", "roll", "logf", "dh", "cx", "cy", "k1"]
STAGE_FREE = {1: ["yaw", "pitch"], 2: ["yaw", "pitch", "roll"], 3: ["yaw", "pitch", "roll", "logf"],
              4: ["yaw", "pitch", "roll", "logf", "dh", "cx", "cy", "k1"]}


@dataclass
class AlignConfig:
    stage: int = 3
    yaw_range_deg: float = 25.0           # search half-width around the initial yaw; >= 180 -> full 360 search
    pitch_range_deg: float = 12.0
    roll_range_deg: float = 6.0
    fov_range_frac: float = 0.25          # focal length may change by +-this fraction (stage >= 3)
    coarse_yaw_step: float | None = None     # None -> ~10 px worth of angle (clipped to 0.05-0.5 deg)
    coarse_pitch_step: float | None = None
    loss: str = "cauchy"                  # least_squares loss. Saturating (cauchy) on purpose: a mean Huber cost let a wrong pose with
                                          # fewer gross outliers beat the true pose in tests (cloud edges = ~17% outliers)
    scale_px: float | None = None         # robust scale; None -> 0.004 * image width
    n_candidates: int = 5
    nms_deg: float = 2.0
    min_confidence: float = 0.3
    stride: int = 2
    # priors (1-sigma) used as soft constraints on the stage's extra parameters; yaw/pitch have none
    prior_sigma: dict = field(default_factory=lambda: dict(roll=4.0, logf=0.12, dh=4.0, cx=0.02, cy=0.02, k1=0.05))
    prior_weight: float = 1.0
    max_nfev: int = 60


@dataclass
class Candidate:
    params: dict
    cost: float
    coarse_cost: float
    camera: Camera


@dataclass
class AlignResult:
    camera: Camera
    params: dict
    cost: float
    residual_px: np.ndarray
    candidates: list
    cost_map: dict
    trace: list
    param_std: dict
    jac_cond: float
    at_bound: list
    config: AlignConfig
    seconds: float
    n_points: int
    dh_m: float = 0.0
    stage_traces: dict = field(default_factory=dict)


def _build_camera(cam0: Camera, p: dict) -> Camera:
    K0 = cam0.intrinsics
    f = np.exp(p.get("logf", 0.0))
    K = Intrinsics(K0.image_width, K0.image_height, K0.fx * f, K0.fy * f, K0.cx + p.get("cx", 0.0) * K0.image_width, K0.cy + p.get("cy", 0.0) * K0.image_width)
    dist = cam0.distortion
    if "k1" in p and p["k1"] != 0.0:
        dist = BrownConrady(k1=p["k1"])
    return Camera(K, Attitude(p["yaw"] % 360.0, p["pitch"], p.get("roll", 0.0)), dist)


def _base_params(cam0: Camera):
    a = cam0.attitude
    return dict(yaw=a.yaw_deg, pitch=a.pitch_deg, roll=a.roll_deg, logf=0.0, dh=0.0, cx=0.0, cy=0.0, k1=0.0)


def _coarse_map(model, cam0, pts, cfg, scale_px):
    """Robust cost over (pitch, yaw), minimised over a small set of roll / focal-length starts (stage >= 2 / >= 3).
    Without this, a focal-length error shifts the apparent yaw whenever the usable columns are off-centre and the search
    locks onto a biased heading. The coarse loss is Cauchy (saturating): ~20% gross outliers such as cloud edges must not
    steer a GLOBAL search; its scale is at least the grid step in pixels so the true basin cannot fall between grid nodes.
    Returns (yaws, pitches, cost, best_roll_idx, best_f_idx, rolls, fscales)."""
    a = cam0.attitude
    px_per_deg = 0.5 * (cam0.intrinsics.fx + cam0.intrinsics.fy) * np.pi / 180.0
    auto = float(np.clip(10.0 / px_per_deg, 0.05, 0.5))
    ystep = cfg.coarse_yaw_step or auto
    pstep = cfg.coarse_pitch_step or auto
    coarse_scale = max(scale_px, 0.8 * max(ystep, pstep) * px_per_deg)
    full = cfg.yaw_range_deg >= 180
    yaws = (np.arange(0.0, 360.0, ystep) if full else np.arange(a.yaw_deg - cfg.yaw_range_deg, a.yaw_deg + cfg.yaw_range_deg + 1e-9, ystep))
    pitches = np.arange(a.pitch_deg - cfg.pitch_range_deg, a.pitch_deg + cfg.pitch_range_deg + 1e-9, pstep)
    rolls = [a.roll_deg] if cfg.stage < 2 else [a.roll_deg - 0.5 * cfg.roll_range_deg, a.roll_deg, a.roll_deg + 0.5 * cfg.roll_range_deg]
    fscales = [1.0] if cfg.stage < 3 else [1 - cfg.fov_range_frac * 0.8, 1 - cfg.fov_range_frac * 0.4, 1.0, 1 + cfg.fov_range_frac * 0.4, 1 + cfg.fov_range_frac * 0.8]
    K0 = cam0.intrinsics
    best = np.full((pitches.size, yaws.size), np.inf)
    ri = np.zeros(best.shape, dtype=int); fi = np.zeros(best.shape, dtype=int)
    for j, fs in enumerate(fscales):
        K = Intrinsics(K0.image_width, K0.image_height, K0.fx * fs, K0.fy * fs, K0.cx, K0.cy)
        for k, rl in enumerate(rolls):
            for i, pt in enumerate(pitches):
                c = yaw_scan_cost(model, K, pts, yaws, pt, rl, loss="cauchy", scale_px=coarse_scale, distortion=cam0.distortion)
                upd = c < best[i]
                best[i] = np.where(upd, c, best[i]); ri[i] = np.where(upd, k, ri[i]); fi[i] = np.where(upd, j, fi[i])
    return yaws, pitches, best, ri, fi, rolls, fscales


def _local_minima(yaws, pitches, cost, k, nms_deg):
    c = cost.copy(); picks = []
    for _ in range(k):
        i = np.unravel_index(np.argmin(c), c.shape)
        if not np.isfinite(c[i]):
            break
        picks.append((float(yaws[i[1]]), float(pitches[i[0]]), float(cost[i])))
        yy, pp = np.meshgrid(yaws, pitches)
        c[(np.abs(((yy - yaws[i[1]] + 180) % 360) - 180) < nms_deg) & (np.abs(pp - pitches[i[0]]) < nms_deg)] = np.inf
    return picks


def _refine(model, cam0, pts, start: dict, free, cfg, scale_px, trace=None):
    base = _base_params(cam0)
    names = [n for n in free]
    x0 = np.array([start[n] for n in names], dtype=float)
    lo, hi = [], []
    for n in names:
        if n == "yaw": lo.append(start["yaw"] - 90); hi.append(start["yaw"] + 90)
        elif n == "pitch": lo.append(base["pitch"] - cfg.pitch_range_deg - 5); hi.append(base["pitch"] + cfg.pitch_range_deg + 5)
        elif n == "roll": lo.append(base["roll"] - cfg.roll_range_deg); hi.append(base["roll"] + cfg.roll_range_deg)
        elif n == "logf": lo.append(np.log(1 - cfg.fov_range_frac)); hi.append(np.log(1 + cfg.fov_range_frac))
        elif n == "dh": lo.append(-15.0); hi.append(15.0)
        elif n in ("cx", "cy"): lo.append(-0.05); hi.append(0.05)
        elif n == "k1": lo.append(-0.15); hi.append(0.15)
    sig = cfg.prior_sigma
    prior_idx = [(i, n) for i, n in enumerate(names) if n in sig]
    step = dict(yaw=0.02, pitch=0.02, roll=0.02, logf=2e-4, dh=0.2, cx=2e-4, cy=2e-4, k1=1e-3)

    def full(x):
        p = dict(start); p.update({n: x[i] for i, n in enumerate(names)}); return p

    def fun(x):
        p = full(x)
        r = residuals_px(_build_camera(cam0, p), model, pts, dh_m=p.get("dh", 0.0)) * np.sqrt(pts.w)
        if prior_idx and cfg.prior_weight > 0:
            pr = np.array([cfg.prior_weight * scale_px * (x[i] - start_prior(n)) / sig[n] for i, n in prior_idx])
            r = np.concatenate([r, pr])
        if trace is not None:
            trace.append(float(np.mean(robust_rho(r[:pts.u.size], "cauchy", scale_px))))
        return r

    def start_prior(n):
        return base[n]

    def jac(x):
        J = np.empty((fun(x).size, x.size))
        for j, n in enumerate(names):
            d = np.zeros_like(x); d[j] = step[n]
            J[:, j] = (fun(x + d) - fun(x - d)) / (2 * step[n])
        return J

    sol = least_squares(fun, np.clip(x0, np.array(lo) + 1e-9, np.array(hi) - 1e-9), jac=jac, bounds=(lo, hi), loss=cfg.loss, f_scale=scale_px, max_nfev=cfg.max_nfev, x_scale=np.array([1.0 if n in ("yaw", "pitch", "roll") else 0.05 for n in names]))
    p = full(sol.x)
    res = residuals_px(_build_camera(cam0, p), model, pts, dh_m=p.get("dh", 0.0))
    cost = float(np.sum(robust_rho(res, "cauchy", scale_px, pts.w)) / max(pts.w.sum(), 1e-9))        # candidate ranking cost
    at_bound = [n for i, n in enumerate(names) if (abs(sol.x[i] - lo[i]) < 1e-6 or abs(sol.x[i] - hi[i]) < 1e-6) and n not in ("yaw",)]
    return p, cost, res, sol, names, at_bound


def align(cam0: Camera, model: SkylineModel, pts: Points, cfg: AlignConfig | None = None) -> AlignResult:
    cfg = cfg or AlignConfig()
    if pts.u.size < 20:
        raise ValueError("too few detected skyline points to align")
    t0 = time.perf_counter()
    scale_px = cfg.scale_px or 0.004 * cam0.intrinsics.image_width
    free = STAGE_FREE[cfg.stage]
    yaws, pitches, cmap, ri, fi, rolls, fscales = _coarse_map(model, cam0, pts, cfg, scale_px)
    picks = _local_minima(yaws, pitches, cmap, cfg.n_candidates, cfg.nms_deg)
    base = _base_params(cam0)
    cands, best, trace = [], None, []
    stage_traces = {}
    for (yw, pt, cc) in picks:
        iy, ip = int(np.argmin(np.abs(yaws - yw))), int(np.argmin(np.abs(pitches - pt)))
        start = dict(base, yaw=yw, pitch=pt, roll=rolls[ri[ip, iy]], logf=float(np.log(fscales[fi[ip, iy]])))
        # progressive stages for this candidate
        p = start; tr = []
        for st in range(1, cfg.stage + 1):
            fr = STAGE_FREE[st]
            p, cost, res, sol, names, at_bound = _refine(model, cam0, pts, dict(base, **p), fr, cfg, scale_px, trace=tr)
        cam = _build_camera(cam0, p)
        cands.append(Candidate(p, cost, cc, cam))
        if best is None or cost < best[1]:
            best = (p, cost, res, sol, names, at_bound, tr)
    cands.sort(key=lambda c: c.cost)
    uniq = []
    for c in cands:                      # different coarse starts often converge to the same solution: keep one
        if not any(abs(((c.params["yaw"] - u.params["yaw"] + 180) % 360) - 180) < 0.25 and abs(c.params["pitch"] - u.params["pitch"]) < 0.25 for u in uniq):
            uniq.append(c)
    cands = uniq
    p, cost, res, sol, names, at_bound, tr = best
    # parameter uncertainty from the final Jacobian (residuals are correlated along the skyline -> optimistic)
    J = sol.jac[: pts.u.size] * np.sqrt(pts.w)[:, None]
    try:
        cov = np.linalg.inv(J.T @ J) * float(np.median(np.abs(res)) / 0.6745) ** 2
        std = {n: float(np.sqrt(max(cov[i, i], 0))) for i, n in enumerate(names)}
        cond = float(np.linalg.cond(J))
    except np.linalg.LinAlgError:
        std, cond = {n: float("nan") for n in names}, float("inf")
    cam = _build_camera(cam0, p)
    return AlignResult(cam, p, cost, res, cands, dict(yaws=yaws, pitches=pitches, cost=cmap), tr, std, cond, at_bound, cfg, time.perf_counter() - t0, int(pts.u.size), p.get("dh", 0.0))
