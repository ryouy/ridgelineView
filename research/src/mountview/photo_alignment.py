"""One-call photo alignment: detect the skyline in a photo, align the terrain skyline, judge the confidence, decide.

Statuses
    accepted   : the correction is applied (confidence gates passed)
    rejected   : alignment ran but failed a confidence gate; the INITIAL camera is returned unchanged (reasons listed)
    no_skyline : too little skyline was detected to attempt an alignment; initial camera returned
Nothing here uses real-photo calibration: thresholds are heuristic (docs/ALIGNMENT.md).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .alignment import AlignConfig, SkylineModel, align, detection_points, estimate_confidence
from .projection import Camera, az_el_from_enu
from .skyline import DETECTORS
from .alignment.skyline_matching import directions_cam


@dataclass
class PhotoAlignment:
    status: str
    camera: Camera                      # applied camera (initial one unless accepted)
    estimated_camera: Camera | None     # what the optimiser found (even when rejected)
    detection: object
    confidence: dict | None
    result: object | None
    reasons: list = field(default_factory=list)
    seconds: dict = field(default_factory=dict)

    @property
    def accepted(self):
        return self.status == "accepted"


def columns_in_az_mask(cam: Camera, az_mask, az_step_deg: float):
    """Image columns whose centre ray (under ``cam``) falls on an azimuth bin flagged in ``az_mask`` (e.g. near-field-dominated)."""
    K = cam.intrinsics
    u = np.arange(K.image_width, dtype=float)
    v = np.full_like(u, K.cy)
    az, _ = az_el_from_enu(directions_cam(K, u, v, cam.distortion) @ cam.R)
    idx = np.rint(az / az_step_deg).astype(int) % len(az_mask)
    return np.asarray(az_mask)[idx]            # works for boolean masks and for float weights alike


def auto_align(img, cam0: Camera, az_deg, el_deg, *, dist_m=None, near_field_sigma_h_m: float | None = None, detector: str = "color_otsu", stage: int = 3, full_circle: bool = False,
               yaw_range_deg: float = 25.0, prior_sigma: dict | None = None, cfg: AlignConfig | None = None, min_point_confidence: float = 0.3,
               accept_threshold: float = 0.6, exclude_az_mask=None, min_points: int = 60, detection=None,
               retry_full_circle_if_rejected: bool = False) -> PhotoAlignment:
    """near_field_sigma_h_m: if given (and dist_m is given), detected points are weighted by the uncertainty-aware near-field weight
    (terrain.diagnostics.near_field_weights) instead of being hard-excluded. exclude_az_mask (hard exclusion) is kept for compatibility."""
    sec = {}
    t = time.perf_counter()
    det = detection if detection is not None else DETECTORS[detector](img)
    sec["detect"] = time.perf_counter() - t
    excl = None if exclude_az_mask is None else columns_in_az_mask(cam0, exclude_az_mask, float(az_deg[1] - az_deg[0]))
    pts = detection_points(det, min_confidence=min_point_confidence, stride=2, exclude_columns=excl)
    if near_field_sigma_h_m and dist_m is not None and pts.u.size:
        from .terrain.diagnostics import near_field_weights
        K = cam0.intrinsics
        w_az = near_field_weights(dist_m, 0.5 * (K.fx + K.fy), 0.004 * K.image_width, near_field_sigma_h_m)
        w_cols = columns_in_az_mask(cam0, w_az, float(az_deg[1] - az_deg[0]))            # per-column weight (same column->azimuth map)
        pts = type(pts)(pts.u, pts.v, pts.w * w_cols[np.clip(pts.u.astype(int), 0, K.image_width - 1)])
    if pts.u.size < min_points:
        return PhotoAlignment("no_skyline", cam0, None, det, None, None, [f"only {pts.u.size} usable skyline points detected (need >= {min_points})"], sec)
    cfg = cfg or AlignConfig(stage=stage, yaw_range_deg=180.0 if full_circle else yaw_range_deg, pitch_range_deg=15.0 if full_circle else 12.0)
    model = SkylineModel(az_deg, el_deg, dist_m)
    t = time.perf_counter()
    res = align(cam0, model, pts, cfg)
    sec["align"] = time.perf_counter() - t
    conf = estimate_confidence(res, pts, model, cam0, coverage=det.coverage, prior_sigma=prior_sigma, accept_threshold=accept_threshold)
    if conf["accept"]:
        return PhotoAlignment("accepted", res.camera, res.camera, det, conf, res, [], sec)
    if retry_full_circle_if_rejected and not full_circle:
        # the initial heading (EXIF compass / magnetic north) may be off by more than the search range: search all 360 degrees.
        # Heading first with roll only (stage <= 2: fewer free parameters = fewer look-alike solutions), then refine locally.
        again = auto_align(img, cam0, az_deg, el_deg, dist_m=dist_m, near_field_sigma_h_m=near_field_sigma_h_m, detector=detector, stage=min(stage, 2), full_circle=True, prior_sigma=None,
                           accept_threshold=accept_threshold, exclude_az_mask=exclude_az_mask, min_points=min_points, detection=det, retry_full_circle_if_rejected=False)
        sec["align_retry"] = again.seconds.get("align", 0.0)
        if again.accepted:
            final = again
            if stage >= 3:
                local = auto_align(img, again.camera, az_deg, el_deg, dist_m=dist_m, near_field_sigma_h_m=near_field_sigma_h_m, detector=detector, stage=stage, full_circle=False, prior_sigma=None,
                                   accept_threshold=accept_threshold, cfg=AlignConfig(stage=stage, yaw_range_deg=6.0, pitch_range_deg=6.0), exclude_az_mask=exclude_az_mask, min_points=min_points,
                                   detection=det, retry_full_circle_if_rejected=False)
                if local.accepted:
                    final = local
            final.reasons = ["accepted only after a full 360-degree heading search (the initial heading was off by more than the search range)"]
            final.seconds = {**sec}
            return final
        return PhotoAlignment("rejected", cam0, res.camera, det, conf, res, conf["reasons"] + ["a full 360-degree retry was also rejected: " + "; ".join(again.reasons)[:200]], sec)
    return PhotoAlignment("rejected", cam0, res.camera, det, conf, res, conf["reasons"], sec)
