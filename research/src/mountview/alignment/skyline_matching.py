"""Matching a detected skyline (pixels) against the terrain-predicted skyline (azimuth -> elevation).

Residuals are computed in ANGLE space: every detected pixel is unprojected with the candidate camera to (azimuth, elevation),
the predicted skyline elevation at that azimuth is interpolated, and the difference is converted back to pixels with the
local focal length. This equals the vertical image error to first order and is cheap to vectorise over yaw
(yaw only adds to the azimuth). Final accuracy is always reported in image space (alignment.errors.skyline_errors).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..projection import Camera, Intrinsics, az_el_from_enu, project_skyline, rotation_enu_to_cam


class SkylineModel:
    """Periodic piecewise-linear elevation-vs-azimuth model of the predicted skyline (NaN samples are dropped)."""

    def __init__(self, az_deg, el_deg, dist_m=None):
        az = np.asarray(az_deg, dtype=float); el = np.asarray(el_deg, dtype=float)
        ok = np.isfinite(el)
        o = np.argsort(az[ok])
        a, e = az[ok][o], el[ok][o]
        self.az, self.el = a, e
        self._xp = np.concatenate([a - 360.0, a, a + 360.0]); self._fp = np.concatenate([e, e, e])
        self.dist = None
        if dist_m is not None:
            d = np.asarray(dist_m, dtype=float)[ok][o]
            self._dp = np.concatenate([d, d, d])
            self.dist = d

    def el_at(self, az_deg):
        return np.interp(np.asarray(az_deg, dtype=float) % 360.0, self._xp, self._fp)

    def dist_at(self, az_deg):
        if self.dist is None:
            raise ValueError("model has no distance information")
        return np.interp(np.asarray(az_deg, dtype=float) % 360.0, self._xp, self._dp)

    def slope_deg_per_deg(self, az_deg, h=0.1):
        return (self.el_at(az_deg + h) - self.el_at(az_deg - h)) / (2 * h)


@dataclass
class Points:
    u: np.ndarray
    v: np.ndarray
    w: np.ndarray            # weights in [0, 1] (detection confidence)


def detection_points(det, *, min_confidence=0.3, stride=1, exclude_columns=None) -> Points:
    """Valid detected columns as points (u = column index, v = detected row)."""
    cols = np.arange(det.width)
    ok = det.valid & (det.confidence >= min_confidence) & np.isfinite(det.y)
    if exclude_columns is not None:
        ok &= ~np.asarray(exclude_columns, dtype=bool)
    idx = cols[ok][::max(1, int(stride))]
    return Points(idx.astype(float), det.y[idx], det.confidence[idx])


def directions_cam(K: Intrinsics, u, v, distortion=None):
    x = (np.asarray(u, dtype=float) - K.cx) / K.fx
    y = (np.asarray(v, dtype=float) - K.cy) / K.fy
    if distortion is not None:
        x, y = distortion.undistort(x, y)
    d = np.stack([x, y, np.ones_like(x)], axis=-1)
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def pixel_scale(K: Intrinsics, v):
    """Pixels per radian of elevation at row v (local vertical scale of a rectilinear image, first order)."""
    return K.fy * (1.0 + ((np.asarray(v, dtype=float) - K.cy) / K.fy) ** 2)


def residuals_px(cam: Camera, model: SkylineModel, pts: Points, *, dh_m: float = 0.0):
    """Signed vertical residual in pixels: (elevation of the detected pixel's ray) - (predicted skyline elevation), px.
    Positive = detected skyline lies ABOVE the prediction in the image (larger elevation)."""
    d_cam = directions_cam(cam.intrinsics, pts.u, pts.v, cam.distortion)
    d_enu = d_cam @ cam.R
    az, el = az_el_from_enu(d_enu)
    pred = model.el_at(az)
    if dh_m:
        pred = pred - np.degrees(dh_m / np.maximum(model.dist_at(az), 100.0))      # raising the eye lowers far terrain's elevation angle
    return np.radians(el - pred) * pixel_scale(cam.intrinsics, pts.v)


def yaw_scan_cost(model: SkylineModel, K: Intrinsics, pts: Points, yaws_deg, pitch_deg, roll_deg, *, loss="huber", scale_px=6.0, distortion=None):
    """Robust cost for MANY yaw values at once (yaw only shifts azimuth). Returns array (n_yaw,)."""
    d_cam = directions_cam(K, pts.u, pts.v, distortion)
    R0 = rotation_enu_to_cam(0.0, pitch_deg, roll_deg)
    az0, el = az_el_from_enu(d_cam @ R0)
    az = (az0[None, :] + np.asarray(yaws_deg)[:, None])
    pred = model.el_at(az)
    r = np.radians(el[None, :] - pred) * pixel_scale(K, pts.v)[None, :]
    return robust_rho(r, loss, scale_px, pts.w[None, :]).sum(axis=1) / max(pts.w.sum(), 1e-9)


def robust_rho(r, loss, c, w=None):
    a = np.abs(r) / c
    if loss == "l2":
        rho = 0.5 * a ** 2
    elif loss == "huber":
        rho = np.where(a <= 1, 0.5 * a ** 2, a - 0.5)
    elif loss == "cauchy":
        rho = 0.5 * np.log1p(a ** 2)
    elif loss == "tukey":
        rho = np.where(a < 4.685, (4.685 ** 2 / 6) * (1 - (1 - (a / 4.685) ** 2) ** 3), 4.685 ** 2 / 6)
    elif loss == "l1":
        rho = a
    else:
        raise ValueError(loss)
    return rho if w is None else rho * w


# ---------------------------------------------------------------- alternative matchers (for the comparison in notebook 09)
def ncc_profile(model: SkylineModel, K: Intrinsics, pts: Points, yaws_deg, pitch_deg, roll_deg, distortion=None, bins=64):
    """Normalised cross-correlation (shape only: offset and scale invariant) between the detected elevation profile and the
    prediction, for many yaws. Returns (n_yaw,) correlation in [-1, 1] (higher = better). Insensitive to pitch."""
    d_cam = directions_cam(K, pts.u, pts.v, distortion)
    az0, el = az_el_from_enu(d_cam @ rotation_enu_to_cam(0.0, pitch_deg, roll_deg))
    out = np.empty(len(yaws_deg))
    for i, y in enumerate(np.asarray(yaws_deg)):
        pred = model.el_at(az0 + y)
        a = el - el.mean(); b = pred - pred.mean()
        den = np.sqrt((a * a).sum() * (b * b).sum())
        out[i] = (a * b).sum() / den if den > 1e-12 else 0.0
    return out


def chamfer_cost(cam: Camera, az_deg, el_deg, det_mask_dt, scale=1.0):
    """Mean distance (px) from the projected predicted skyline to the nearest detected skyline pixel, using a precomputed
    distance transform ``det_mask_dt`` of the detection image (cv2.distanceTransform of the inverted mask)."""
    seg = project_skyline(cam, az_deg, el_deg, max_step_px=1.0)["segments"]
    H, W = det_mask_dt.shape
    tot, n = 0.0, 0
    for us, vs in seg:
        x = np.rint(us * scale).astype(int); y = np.rint(vs * scale).astype(int)
        m = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        if m.any():
            tot += float(det_mask_dt[y[m], x[m]].sum()); n += int(m.sum())
    return np.inf if n == 0 else tot / n / scale


def detection_distance_transform(det, scale=0.25):
    W, H = det.width, det.height
    w, h = max(8, round(W * scale)), max(8, round(H * scale))
    mask = np.ones((h, w), np.uint8)
    ok = det.valid & np.isfinite(det.y)
    xs = np.rint(np.arange(W)[ok] * scale).astype(int).clip(0, w - 1); ys = np.rint(det.y[ok] * scale).astype(int).clip(0, h - 1)
    mask[ys, xs] = 0
    return cv2.distanceTransform(mask, cv2.DIST_L2, 3), scale
