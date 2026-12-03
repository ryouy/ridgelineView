"""Confidence of an automatic alignment and the accept/reject decision.

All thresholds are HEURISTIC (tuned on synthetic images only, see docs/ALIGNMENT.md); the score is not a calibrated
probability. Components (each in [0, 1]):
  fit       robust inlier fraction of skyline points and RMS of inliers
  coverage  share of image columns with a usable detected skyline
  margin    best vs. second-best *distinct* candidate (distinctiveness against look-alike ridges)
  yaw_info  relief of the predicted skyline + formal yaw uncertainty (a flat skyline cannot fix the heading)
  prior     consistency with the initial pose when its uncertainty is known (sensor / EXIF)
  peaks     agreement of local maxima (summits) of the detected and the predicted skyline
Hard gates reject the correction regardless of the combined score. Defaults (accept >= 0.60, tight-inlier share >= 0.80,
best/second-best tight-inlier share >= 1.15) were chosen from 360 synthetic alignment trials (4 images x 90 initial-error cases):
all 150 correct poses had inlier share >= 0.84, all wrong ones <= 0.77. Looser values (0.55 / 0.5 / 1.08) accepted wrong poses.
They are heuristics for SYNTHETIC images and must be re-calibrated on real photographs.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from ..projection import az_el_from_enu
from .skyline_matching import SkylineModel, Points, directions_cam, residuals_px


def _peak_agreement(res, pts, model, cam, az_tol=0.25, prominence_deg=0.12):
    d_cam = directions_cam(cam.intrinsics, pts.u, pts.v, cam.distortion)
    az, el = az_el_from_enu(d_cam @ cam.R)
    rel = (az - az.mean() + 180) % 360 - 180
    o = np.argsort(rel)
    a, e = az[o], el[o]
    if a.size < 20:
        return None
    step = max((a.max() - a.min()) / 400, 1e-3)
    grid = np.arange(a.min(), a.max(), step)
    # detected profile resampled on an azimuth grid (columns map to unevenly spaced azimuths)
    e_det = np.interp(grid, a, e)
    k = max(1, int(0.15 / step))
    smooth = lambda x: np.convolve(x, np.ones(k) / k, mode="same") if k > 1 else x
    pd_, _ = find_peaks(smooth(e_det), prominence=prominence_deg)
    pp_, _ = find_peaks(smooth(model.el_at(grid)), prominence=prominence_deg)
    if pd_.size == 0 and pp_.size == 0:
        return None
    if pd_.size == 0 or pp_.size == 0:
        return 0.0
    matched = sum(1 for g in pd_ if np.min(np.abs(grid[pp_] - grid[g])) <= az_tol)
    return float(matched / max(1, min(pd_.size, pp_.size)))


def estimate_confidence(res, pts: Points, model: SkylineModel, cam0, *, coverage: float | None = None,
                        prior_sigma: dict | None = None, accept_threshold: float = 0.6, distinct_deg: float = 1.5):
    cfg = res.config
    W = cam0.intrinsics.image_width
    scale = cfg.scale_px or 0.004 * W
    r = np.abs(res.residual_px)
    w = pts.w / max(pts.w.sum(), 1e-9)
    inl = r < 1.0 * scale                   # tight: a pose whose typical error is several pixels is not a good fit
    inlier_frac = float((w * inl).sum())
    rms_in = float(np.sqrt(np.average(r[inl] ** 2, weights=pts.w[inl]))) if inl.any() else float("inf")
    c_fit = inlier_frac * float(np.exp(-0.5 * (rms_in / (0.6 * scale)) ** 2))
    cov = float(coverage if coverage is not None else min(1.0, pts.u.size * cfg.stride / W))
    c_cov = float(np.clip((cov - 0.15) / 0.35, 0, 1))
    # distinctiveness against the second-best distinct candidate
    best = res.candidates[0]
    second = next((c for c in res.candidates[1:] if abs(((c.params["yaw"] - best.params["yaw"] + 180) % 360) - 180) > distinct_deg
                   or abs(c.params["pitch"] - best.params["pitch"]) > distinct_deg), None)
    ratio = (second.cost / max(best.cost, 1e-9)) if second else None          # informational: gross outliers add the same constant to every candidate
    inl_ratio = None
    if second is not None:                                                    # distinctiveness is judged on the tight-inlier shares
        r2 = np.abs(residuals_px(second.camera, model, pts, dh_m=second.params.get("dh", 0.0)))
        inl2 = float((w * (r2 < 1.0 * scale)).sum())
        inl_ratio = inlier_frac / max(inl2, 1e-3)
    c_margin = 1.0 if inl_ratio is None else float(np.clip((inl_ratio - 1.0) / 0.6, 0, 1))
    # yaw information: predicted-skyline relief in the visible azimuth range + formal uncertainty
    d_cam = directions_cam(res.camera.intrinsics, pts.u, pts.v, res.camera.distortion)
    az_i, _ = az_el_from_enu(d_cam @ res.camera.R)
    slope_rms = float(np.sqrt(np.mean(model.slope_deg_per_deg(az_i) ** 2)))
    yaw_std = res.param_std.get("yaw", float("nan"))
    c_info = float(np.clip(slope_rms / 0.08, 0, 1)) * float(np.exp(-0.5 * (max((yaw_std if np.isfinite(yaw_std) else 9.0) - 0.3, 0) / 0.5) ** 2))
    # prior consistency
    d_yaw = ((res.params["yaw"] - cam0.attitude.yaw_deg + 180) % 360) - 180
    d_pitch = res.params["pitch"] - cam0.attitude.pitch_deg
    d_roll = res.params["roll"] - cam0.attitude.roll_deg
    d_f = float(np.exp(res.params["logf"]) - 1.0)
    z = None
    c_prior = 1.0
    if prior_sigma:
        zs = [abs(d_yaw) / prior_sigma["yaw"] if "yaw" in prior_sigma else 0, abs(d_pitch) / prior_sigma["pitch"] if "pitch" in prior_sigma else 0,
              abs(d_roll) / prior_sigma["roll"] if "roll" in prior_sigma else 0, abs(d_f) / prior_sigma["fov_frac"] if "fov_frac" in prior_sigma else 0]
        z = float(max(zs)); c_prior = float(np.exp(-0.5 * max(z - 2.0, 0.0) ** 2))
    c_peaks = _peak_agreement(res, pts, model, res.camera)
    comps = dict(fit=c_fit, coverage=c_cov, margin=c_margin, yaw_info=c_info, prior=c_prior)
    weights = dict(fit=2.0, coverage=1.0, margin=2.0, yaw_info=1.5, prior=1.0)
    if c_peaks is not None:
        comps["peaks"] = c_peaks; weights["peaks"] = 1.0
    floor = dict(peaks=0.25)                # secondary evidence: noisy peaks must not veto an otherwise excellent fit
    overall = float(np.exp(sum(weights[k] * np.log(max(comps[k], floor.get(k, 1e-3))) for k in comps) / sum(weights.values())))
    if res.at_bound:
        overall *= 0.5
    reasons = []
    if cov < 0.2: reasons.append(f"detected skyline covers only {cov:.0%} of the image")
    if inlier_frac < 0.8: reasons.append(f"only {inlier_frac:.0%} of skyline points fit")
    if inl_ratio is not None and inl_ratio < 1.15: reasons.append(f"best candidate is not distinct (inlier share only {inl_ratio:.2f}x the second-best): look-alike ridge")
    if slope_rms < 0.02: reasons.append(f"skyline is too flat to fix the heading (slope rms {slope_rms:.3f} deg/deg)")
    if np.isfinite(yaw_std) and yaw_std > 1.0: reasons.append(f"yaw uncertainty {yaw_std:.2f} deg")
    if res.at_bound: reasons.append("parameters hit their search bounds: " + ", ".join(res.at_bound))
    if z is not None and z > 4.0: reasons.append(f"correction is {z:.1f} sigma away from the initial pose")
    if overall < accept_threshold: reasons.append(f"combined confidence {overall:.2f} < {accept_threshold}")
    return dict(overall=overall, components=comps, accept=not reasons, reasons=reasons,
                details=dict(inlier_frac=inlier_frac, rms_inlier_px=rms_in, coverage=cov, second_best_cost_ratio=ratio, second_best_inlier_ratio=inl_ratio, slope_rms=slope_rms,
                             yaw_std_deg=yaw_std, corrections=dict(yaw=d_yaw, pitch=d_pitch, roll=d_roll, fov_frac=d_f), prior_z=z, jac_cond=res.jac_cond))
