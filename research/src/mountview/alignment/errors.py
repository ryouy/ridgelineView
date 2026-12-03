"""Skyline error measurement and residual diagnosis (separating pose-like error from terrain-like error)."""
from __future__ import annotations

import numpy as np

from ..evaluation.metrics import skyline_pixel_errors
from ..projection import Camera, skyline_columns


def predicted_columns(cam: Camera, az_deg, el_deg):
    return skyline_columns(cam, az_deg, el_deg)


def skyline_errors(cam: Camera, az_deg, el_deg, gt_cols, *, valid=None):
    """Error of the predicted skyline against ground-truth columns (NaN in gt = not evaluated).
    ``valid`` optional boolean per column. Returns metrics dict plus 'coverage' (share of evaluated columns where the
    prediction exists) -- errors over undetected columns are never silently dropped from the coverage figure."""
    pred = predicted_columns(cam, az_deg, el_deg)
    gt = np.asarray(gt_cols, dtype=float)
    ev = np.isfinite(gt)
    if valid is not None:
        ev &= np.asarray(valid, dtype=bool)
    both = ev & np.isfinite(pred)
    f = 0.5 * (cam.intrinsics.fx + cam.intrinsics.fy)
    m = skyline_pixel_errors(np.where(both, pred, np.nan), np.where(both, gt, np.nan), f)
    m["coverage"] = float(both.sum() / max(ev.sum(), 1))
    m["n_evaluated"] = int(ev.sum())
    return m


def decompose_residual(err_px, cx=None):
    """Fit err(x) = a + b*(x-cx) + c*(x-cx)^2 (least squares) and report how much each term explains.

    a (offset)  -> typically absorbed by pitch;  b (tilt) -> roll (or yaw-induced slope);  c (curvature) -> field of view.
    ``rms_remaining`` is what no smooth camera change explains: terrain/DEM error, detection noise or unmodelled effects.
    A good fit with large a/b/c does NOT prove those parameters are wrong -- a smooth terrain error can mimic them."""
    e = np.asarray(err_px, dtype=float)
    x = np.arange(e.size, dtype=float)
    ok = np.isfinite(e)
    if ok.sum() < 10:
        return dict(n=int(ok.sum()))
    cx = (e.size - 1) / 2 if cx is None else cx
    t = (x[ok] - cx) / max(e.size, 1)
    A = np.stack([np.ones_like(t), t, t * t], 1)
    coef, *_ = np.linalg.lstsq(A, e[ok], rcond=None)
    rem = e[ok] - A @ coef
    return dict(n=int(ok.sum()), offset_px=float(coef[0]), tilt_px_per_width=float(coef[1]), curvature_px=float(coef[2]),
                rms_total=float(np.sqrt(np.mean(e[ok] ** 2))), rms_remaining=float(np.sqrt(np.mean(rem ** 2))))
