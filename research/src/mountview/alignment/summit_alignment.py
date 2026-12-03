"""Camera pose from user-specified summit correspondences (independent of skyline matching).

The user clicks a distinctive summit in the photo (pixel u, v) and names the database peak it is. Each correspondence gives a
viewing DIRECTION in the world (azimuth, elevation from the observer, curvature included) and a pixel. The camera attitude
(yaw, pitch, roll) and, with enough points, the focal length follow from minimising the reprojection error.

Identifiability (principal point fixed, no distortion):
    1 summit : yaw, pitch                    (roll and focal length stay at their initial values)  -> exactly determined
    2 summits: yaw, pitch, focal length      (their separation fixes the scale; roll stays)         -> over-determined by 1 equation
    3 summits: yaw, pitch, roll, focal length with weak priors on roll / focal length
Parameters that the data cannot fix keep their initial value and are listed in ``fixed``; a Gaussian prior keeps the rest sane
and the reported standard deviations include it. Outlying summits (wrong pairing) show up as large per-summit residuals.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from ..projection import Attitude, Camera, Intrinsics, direction_enu, rotation_enu_to_cam


@dataclass
class Correspondence:
    u: float                 # pixel in the FULL-resolution upright photo
    v: float
    az_deg: float            # direction to the peak from the observer
    el_deg: float
    name: str = ""
    peak_id: str | None = None
    distance_m: float | None = None
    weight: float = 1.0


@dataclass
class SummitFit:
    camera: Camera
    params: dict
    residual_px: list                   # per correspondence: (du, dv, norm) predicted - clicked
    rms_px: float
    free: list
    fixed: list
    param_std: dict
    n: int
    warnings: list = field(default_factory=list)
    cond: float = float("inf")
    moved: dict = field(default_factory=dict)       # change relative to the initial camera


def _cam(cam0: Camera, yaw, pitch, roll, logf) -> Camera:
    K = cam0.intrinsics
    f = np.exp(logf)
    return Camera(Intrinsics(K.image_width, K.image_height, K.fx * f, K.fy * f, K.cx, K.cy), Attitude(yaw % 360.0, pitch, roll), cam0.distortion)


def _project(cam: Camera, az, el):
    pc = direction_enu(az, el) @ cam.R.T
    z = np.where(pc[:, 2] > 1e-9, pc[:, 2], np.nan)
    x, y = pc[:, 0] / z, pc[:, 1] / z
    if cam.distortion is not None:
        x, y = cam.distortion.distort(x, y)
    K = cam.intrinsics
    return K.fx * x + K.cx, K.fy * y + K.cy


def estimate_pose_from_summits(cam0: Camera, corr: list, *, roll_sigma_deg: float = 4.0, logf_sigma: float = 0.12, allow_focal: bool = True,
                               allow_roll: bool = True, multistart_yaw: int = 12, prior_strength_px: float = 3.0) -> SummitFit:
    n = len(corr)
    if n < 1:
        raise ValueError("at least one summit correspondence is needed")
    az = np.array([c.az_deg for c in corr]); el = np.array([c.el_deg for c in corr])
    uv = np.array([[c.u, c.v] for c in corr], dtype=float); wt = np.sqrt(np.array([c.weight for c in corr], dtype=float))
    free = ["yaw", "pitch"]
    if n >= 2 and allow_focal:
        free.append("logf")
    if n >= 3 and allow_roll:
        free.append("roll")
    a0 = cam0.attitude
    base = dict(yaw=a0.yaw_deg, pitch=a0.pitch_deg, roll=a0.roll_deg, logf=0.0)
    prior = dict(roll=(a0.roll_deg, roll_sigma_deg), logf=(0.0, logf_sigma))
    scale = 0.5 * (cam0.intrinsics.fx + cam0.intrinsics.fy)

    def unpack(x):
        p = dict(base); p.update({k: x[i] for i, k in enumerate(free)}); return p

    def resid(x):
        p = unpack(x); u, v = _project(_cam(cam0, p["yaw"], p["pitch"], p["roll"], p["logf"]), az, el)
        r = np.concatenate([(u - uv[:, 0]) * wt, (v - uv[:, 1]) * wt])
        r = np.where(np.isfinite(r), r, 1e4)
        # weak Gaussian priors, expressed as 'prior_strength_px' pixels of residual per prior sigma: they only stabilise
        # poorly conditioned cases and must not outweigh the data
        extra = [(p[k] - prior[k][0]) / prior[k][1] * prior_strength_px for k in free if k in prior and n >= 2]
        return np.concatenate([r, np.array(extra, dtype=float)]) if extra else r

    best = None
    starts = [(a0.yaw_deg + 360.0 * k / multistart_yaw) % 360.0 for k in range(multistart_yaw)] + [a0.yaw_deg]
    for y0 in starts:
        for p0 in (a0.pitch_deg, float(np.mean(el))):
            x0 = np.array([{"yaw": y0, "pitch": p0, "roll": a0.roll_deg, "logf": 0.0}[k] for k in free], dtype=float)
            try:
                s = least_squares(resid, x0, method="lm", x_scale=np.array([1.0 if k != "logf" else 0.05 for k in free]), max_nfev=200)
            except Exception:
                continue
            if best is None or s.cost < best.cost:
                best = s
    p = unpack(best.x)
    cam = _cam(cam0, p["yaw"], p["pitch"], p["roll"], p["logf"])
    u, v = _project(cam, az, el)
    res = [(float(a - c.u), float(b - c.v), float(np.hypot(a - c.u, b - c.v))) for a, b, c in zip(u, v, corr)]
    rms = float(np.sqrt(np.mean([r[2] ** 2 for r in res])))
    J = best.jac
    warnings = []
    try:
        s2 = float(np.sum(best.fun ** 2) / max(2 * n - len(free), 1)) if 2 * n > len(free) else 1.0
        cov = np.linalg.inv(J.T @ J) * s2
        std = {k: float(np.sqrt(max(cov[i, i], 0))) for i, k in enumerate(free)}
        cond = float(np.linalg.cond(J[:2 * n]))          # conditioning of the DATA alone (priors would hide degeneracy)
    except np.linalg.LinAlgError:
        std, cond = {k: float("nan") for k in free}, float("inf")
    if n == 1:
        warnings.append("one summit fixes only yaw and pitch; roll and focal length keep their initial values")
    if n == 2 and allow_focal:
        warnings.append("two summits: focal length is estimated from their separation; roll is not estimated")
    if cond > 1e4:
        warnings.append(f"poorly conditioned (cond {cond:.1e}): the summits are nearly collinear/too close to separate the parameters")
    if n >= 3 and rms > 0.02 * scale:
        warnings.append(f"large residual (rms {rms:.0f} px): a pairing may be wrong or the summit click is off; check the per-summit residuals")
    if any(not np.isfinite(r[2]) for r in res):
        warnings.append("a summit projects behind the camera")
    moved = dict(yaw=((p["yaw"] - a0.yaw_deg + 180) % 360) - 180, pitch=p["pitch"] - a0.pitch_deg, roll=p["roll"] - a0.roll_deg, fov_frac=float(np.exp(p["logf"]) - 1))
    return SummitFit(cam, p, res, rms, free, [k for k in ("yaw", "pitch", "roll", "logf") if k not in free], std, n, warnings, cond, moved)


def correspondences_from_clicks(pairs, peaks) -> list:
    """pairs: [{x, y, peak_index | peak_id}] ; peaks: the terrain's peak dicts (azimuth_deg, elevation_deg, name_ja, id, distance_m)."""
    by_id = {p.get("id"): p for p in peaks if p.get("id") is not None}
    out = []
    for q in pairs:
        p = by_id.get(q.get("peak_id")) if q.get("peak_id") is not None else peaks[int(q["peak_index"])]
        out.append(Correspondence(float(q["x"]), float(q["y"]), float(p["azimuth_deg"]), float(p["elevation_deg"]), p.get("name_ja", ""), p.get("id"), p.get("distance_m")))
    return out
