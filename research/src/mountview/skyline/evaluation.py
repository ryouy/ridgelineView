"""Evaluation of skyline detections against a ground-truth column array (human annotation or synthetic truth)."""
from __future__ import annotations

import numpy as np

from ..evaluation.metrics import _stats, pixel_to_angle_deg


def evaluate_detection(det, gt_cols, f_px: float, *, wrong_px: float = 8.0, min_confidence: float = 0.0):
    """Metrics over the annotated columns (NaN in gt = not evaluated, e.g. hidden by cloud).

    * detection_rate : annotated columns for which the detector returned a valid value
    * error stats    : MAE/RMSE/median/P95/max (px and deg) over columns that were annotated AND detected
    * false_rate     : share of *detected* annotated columns whose error exceeds ``wrong_px``
    * spurious_rate  : valid detections at columns the annotation excluded (e.g. clouds)  [not counted as errors above]
    Errors of undetected columns are NOT silently dropped from the picture: detection_rate is always reported next to them."""
    gt = np.asarray(gt_cols, dtype=float)
    pred = det.masked(min_confidence)
    ev = np.isfinite(gt)
    both = ev & np.isfinite(pred)
    e = pred[both] - gt[both]
    return dict(n_annotated=int(ev.sum()), detection_rate=float(both.sum() / max(ev.sum(), 1)),
                px=_stats(e), deg=_stats(pixel_to_angle_deg(e, f_px)), false_rate=float((np.abs(e) > wrong_px).mean()) if e.size else float("nan"),
                spurious_rate=float((np.isfinite(pred) & ~ev).sum() / max((~ev).sum(), 1)) if (~ev).any() else 0.0,
                seconds=det.seconds, error_px=np.where(both, pred - gt, np.nan))
