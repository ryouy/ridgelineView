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


KINDS = ("cloud", "tree", "building", "wire_pole", "haze", "other")


def evaluate_by_kind(det, ann, f_px: float, *, wrong_px: float = 8.0):
    """Behaviour of a detector inside the ranges the annotator marked as hidden/uncertain, per kind
    (cloud / tree / building / wire_pole / haze / other).

    For each kind: number of columns, the share where the detector returned a VALID value (a valid value over a cloud or a
    building is a candidate false detection), and -- when the annotator also drew their best estimate of the hidden ridge
    through the range -- the error statistics of those valid detections against that estimate (false detections have errors
    above ``wrong_px``). Ranges without a ``uncertain_kinds`` entry count as 'other'. Returns {} if nothing was marked."""
    from ..evaluation.annotations import skyline_to_columns
    W = det.width
    raw = skyline_to_columns(ann, W, mask_uncertain=False)
    out = {}
    kinds = list(getattr(ann, "uncertain_kinds", []) or [])
    for i, (x0, x1) in enumerate(ann.uncertain_x_ranges):
        k = kinds[i] if i < len(kinds) else "other"
        cols = np.arange(int(max(0, np.floor(x0))), int(min(W - 1, np.ceil(x1))) + 1)
        d = out.setdefault(k, dict(columns=0, valid_detections=0, with_estimate=0, wrong=0, errors=[]))
        d["columns"] += cols.size
        v = np.isfinite(det.masked())[cols]
        d["valid_detections"] += int(v.sum())
        e = (det.masked()[cols] - raw[cols])
        m = v & np.isfinite(e)
        d["with_estimate"] += int(m.sum()); d["wrong"] += int((np.abs(e[m]) > wrong_px).sum()); d["errors"] += list(e[m])
    for k, d in out.items():
        e = np.asarray(d.pop("errors"), dtype=float)
        d["valid_detection_share"] = d["valid_detections"] / max(d["columns"], 1)
        d["wrong_share_of_valid_with_estimate"] = d["wrong"] / d["with_estimate"] if d["with_estimate"] else None
        d["median_abs_error_px"] = float(np.median(np.abs(e))) if e.size else None
    return out
