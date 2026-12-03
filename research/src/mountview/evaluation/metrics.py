"""Evaluation metrics for overlay vs annotated scenery (spec 23). All implemented and unit-tested on
synthetic inputs only; they have NOT been applied to real photographs yet.

Pixel error is converted to angle with the pinhole model: angle = atan(dy / f_px), f_px = focal length in pixels.
"""
from __future__ import annotations

import numpy as np


def f_px_from_fov(width_px, hfov_deg):
    return (width_px / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)


def pixel_to_angle_deg(dpx, f_px):
    return np.degrees(np.arctan2(np.asarray(dpx, dtype=float), f_px))


def _stats(e):
    e = np.asarray(e, dtype=float)
    e = e[np.isfinite(e)]
    if e.size == 0:
        return dict(n=0, mae=np.nan, rmse=np.nan, median=np.nan, p95=np.nan, max=np.nan, bias=np.nan)
    a = np.abs(e)
    return dict(n=int(e.size), mae=float(a.mean()), rmse=float(np.sqrt((e**2).mean())), median=float(np.median(a)),
                p95=float(np.percentile(a, 95)), max=float(a.max()), bias=float(e.mean()))


def skyline_pixel_errors(pred_y, gt_y, f_px):
    """Per-column vertical skyline error (pred - gt, pixels; +y is downward). NaN columns are skipped.
    Returns {'px': stats, 'deg': stats, 'error_px': array}."""
    pred_y = np.asarray(pred_y, dtype=float)
    gt_y = np.asarray(gt_y, dtype=float)
    if pred_y.shape != gt_y.shape:
        raise ValueError("pred and gt must have the same number of columns")
    e = pred_y - gt_y
    return dict(px=_stats(e), deg=_stats(pixel_to_angle_deg(e, f_px)), error_px=e)


def peak_position_errors(pred, gt, f_px):
    """pred, gt: dict name -> (x, y). Matches by name. Returns per-peak errors and stats; unmatched listed."""
    common = sorted(set(pred) & set(gt))
    rows, dx, dy, dist = [], [], [], []
    for n in common:
        ex, ey = pred[n][0] - gt[n][0], pred[n][1] - gt[n][1]
        rows.append(dict(name=n, dx_px=ex, dy_px=ey, dist_px=float(np.hypot(ex, ey)),
                         dist_deg=float(pixel_to_angle_deg(np.hypot(ex, ey), f_px))))
        dx.append(ex); dy.append(ey); dist.append(np.hypot(ex, ey))
    return dict(per_peak=rows, dx=_stats(dx), dy=_stats(dy), dist_px=_stats(dist),
                dist_deg=_stats(pixel_to_angle_deg(np.array(dist), f_px)),
                missing_in_pred=sorted(set(gt) - set(pred)), extra_in_pred=sorted(set(pred) - set(gt)))


def recognition_prf(pred_names, gt_names, hidden_but_predicted=()):
    """Precision / recall / F1 of displayed peak names against annotated visible peaks.
    ``hidden_but_predicted``: names shown by the app although the annotator marked them hidden -> false-display rate."""
    p, g = set(pred_names), set(gt_names)
    tp = len(p & g)
    prec = tp / len(p) if p else np.nan
    rec = tp / len(g) if g else np.nan
    f1 = 2 * prec * rec / (prec + rec) if (p and g and (prec + rec) > 0) else np.nan
    false_disp = len(set(hidden_but_predicted) & p) / len(p) if p else np.nan
    return dict(tp=tp, fp=len(p - g), fn=len(g - p), precision=prec, recall=rec, f1=f1, hidden_shown_rate=false_disp)
