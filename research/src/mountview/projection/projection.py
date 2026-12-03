"""Perspective projection of ENU directions/points into a camera image (and back).

Terrain points are projected as *directions* from the observer: the camera is at the ENU origin, so only
``v = (E, N, U)`` relative to the camera matters. Points behind the camera (z <= eps) are never projected.
"""
from __future__ import annotations

import numpy as np

from .camera_model import Camera, az_el_from_enu, direction_enu

EPS_Z = 1e-9


def project_vectors(cam: Camera, v_enu, *, clip_to_image: bool = False, margin_px: float = 0.0):
    """Project ENU vectors (...,3) -> (u, v, depth, valid).

    depth is z in the camera frame (distance along the optical axis, same unit as the input vectors for
    metric points, or unit-vector z for directions). ``valid`` = in front of the camera (and, if
    ``clip_to_image``, inside the image extended by ``margin_px``). Invalid entries have u = v = NaN."""
    v_enu = np.asarray(v_enu, dtype=float)
    pc = v_enu @ cam.R.T                       # camera-frame coordinates
    z = pc[..., 2]
    front = z > EPS_Z
    zs = np.where(front, z, 1.0)
    x, y = pc[..., 0] / zs, pc[..., 1] / zs
    keep = front
    if cam.distortion is not None:
        lim = getattr(cam.distortion, "valid_radius", None)
        if lim is not None:      # beyond the radius where the radial polynomial stops being monotonic the model folds back
            keep = keep & (np.hypot(x, y) <= lim())
        x, y = cam.distortion.distort(x, y)
    K = cam.intrinsics
    u = K.fx * x + K.cx
    v = K.fy * y + K.cy
    valid = keep & np.isfinite(u) & np.isfinite(v)
    if clip_to_image:
        valid &= in_image(cam, u, v, margin_px)
    return np.where(valid, u, np.nan), np.where(valid, v, np.nan), z, valid


def project_az_el(cam: Camera, az_deg, el_deg, **kw):
    return project_vectors(cam, direction_enu(az_deg, el_deg), **kw)


def in_image(cam: Camera, u, v, margin_px: float = 0.0):
    """True where the pixel is inside the image (extent [-0.5, W-0.5] x [-0.5, H-0.5], expanded by margin)."""
    K = cam.intrinsics
    u = np.asarray(u); v = np.asarray(v)
    with np.errstate(invalid="ignore"):
        return ((u >= -0.5 - margin_px) & (u <= K.image_width - 0.5 + margin_px)
                & (v >= -0.5 - margin_px) & (v <= K.image_height - 0.5 + margin_px))


def unproject_pixels(cam: Camera, u, v):
    """Pixel -> unit ENU direction of the viewing ray (undistorting when the camera has a lens model)."""
    K = cam.intrinsics
    x = (np.asarray(u, dtype=float) - K.cx) / K.fx
    y = (np.asarray(v, dtype=float) - K.cy) / K.fy
    if cam.distortion is not None:
        x, y = cam.distortion.undistort(x, y)
    pc = np.stack([x, y, np.ones_like(x)], axis=-1)
    pc /= np.linalg.norm(pc, axis=-1, keepdims=True)
    return pc @ cam.R                            # R is orthonormal: v_enu = R^T x_cam  ->  row-vector form x @ R


def pixel_to_az_el(cam: Camera, u, v):
    return az_el_from_enu(unproject_pixels(cam, u, v))


def view_azimuth_range(cam: Camera, n_edge: int = 64):
    """(az_min, az_max, spans_zenith). Azimuth interval covered by the image border, in degrees (az_max may exceed 360
    if the interval wraps through north). If the optical axis is within the FOV of straight up/down, the azimuth
    range is the full circle."""
    K = cam.intrinsics
    W, H = K.image_width, K.image_height
    us = np.concatenate([np.linspace(-0.5, W - 0.5, n_edge), np.full(n_edge, W - 0.5), np.linspace(W - 0.5, -0.5, n_edge), np.full(n_edge, -0.5)])
    vs = np.concatenate([np.full(n_edge, -0.5), np.linspace(-0.5, H - 0.5, n_edge), np.full(n_edge, H - 0.5), np.linspace(H - 0.5, -0.5, n_edge)])
    d = unproject_pixels(cam, us, vs)
    # does the view contain the zenith or nadir?
    for pole in (np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0])):
        pc = cam.R @ pole
        if pc[2] > EPS_Z:
            u, v, _, ok = project_vectors(cam, pole)
            if ok and in_image(cam, u, v):
                return 0.0, 360.0, True
    az, _ = az_el_from_enu(d)
    # unwrap around the centre azimuth to find the covered interval
    c = np.degrees(np.arctan2(*(np.mean(np.stack([np.sin(np.radians(az)), np.cos(np.radians(az))]), axis=1))))
    rel = (az - c + 180.0) % 360.0 - 180.0
    return float(c + rel.min()), float(c + rel.max()), False


def densify_skyline(az_deg, el_deg, cam: Camera, max_step_px: float = 0.4):
    """Linear (periodic) resampling of a skyline so neighbouring samples are <= ~max_step_px apart in the image.
    Returns (az, el) restricted to the view's azimuth range (+ small margin) or all 360 deg when the view contains a pole."""
    az_deg = np.asarray(az_deg, dtype=float); el_deg = np.asarray(el_deg, dtype=float)
    ok = np.isfinite(el_deg)
    az_k, el_k = az_deg[ok], el_deg[ok]
    a0, a1, pole = view_azimuth_range(cam)
    margin = 1.0
    f = float(max(cam.intrinsics.fx, cam.intrinsics.fy))
    # worst-case image stretch factor at the border is 1/cos^2(half-diagonal); use the dfov
    stretch = 1.0 / max(np.cos(np.radians(min(cam.intrinsics.dfov_deg / 2, 80.0))) ** 2, 0.05)
    step = float(np.clip(max_step_px / (f * np.pi / 180.0 * stretch), 0.0005, 0.25))
    grid = np.arange(a0 - margin, a1 + margin + 1e-9, step) if not pole else np.arange(0.0, 360.0, step)
    az_g = grid % 360.0
    # periodic interpolation
    xp = np.concatenate([az_k - 360.0, az_k, az_k + 360.0])
    fp = np.concatenate([el_k, el_k, el_k])
    order = np.argsort(xp, kind="stable")
    el_g = np.interp(az_g, xp[order], fp[order])
    return az_g, el_g


def project_skyline(cam: Camera, az_deg, el_deg, *, max_step_px: float = 0.4, extra_margin_px: float = 200.0):
    """Project a skyline (elevation per azimuth) to the image.

    Returns a dict: u, v (dense polyline in azimuth order, NaN where the point is behind the camera or absurdly far
    outside the image), az, el (the resampled samples) and segments (list of (u, v) arrays split at NaNs)."""
    az_g, el_g = densify_skyline(az_deg, el_deg, cam, max_step_px)
    u, v, z, ok = project_az_el(cam, az_g, el_g)
    far = ~in_image(cam, u, v, extra_margin_px)
    u = np.where(far, np.nan, u); v = np.where(far, np.nan, v)
    # order by azimuth relative to the view centre so the polyline is continuous across 0/360
    if az_g.size:
        c = np.degrees(np.arctan2(np.mean(np.sin(np.radians(az_g))), np.mean(np.cos(np.radians(az_g)))))
        rel = (az_g - c + 180.0) % 360.0 - 180.0
        order = np.argsort(rel, kind="stable")
        az_g, el_g, u, v = az_g[order], el_g[order], u[order], v[order]
    return dict(u=u, v=v, az=az_g, el=el_g, segments=split_nan_segments(u, v))


def split_nan_segments(u, v):
    good = np.isfinite(u) & np.isfinite(v)
    if not good.any():
        return []
    idx = np.flatnonzero(np.diff(np.concatenate([[0], good.astype(int), [0]])))
    return [(u[a:b], v[a:b]) for a, b in zip(idx[::2], idx[1::2])]


def skyline_columns(cam: Camera, az_deg, el_deg):
    """Skyline height per pixel column: v_top[u] for u = 0..W-1 (NaN where the skyline does not cross the column).
    When several samples fall into one column, the smallest v (highest in the image) is kept (silhouette top)."""
    W = cam.intrinsics.image_width
    seg = project_skyline(cam, az_deg, el_deg)
    out = np.full(W, np.nan)
    for us, vs in seg["segments"]:
        cols = np.rint(us).astype(int)
        m = (cols >= 0) & (cols < W)
        if not m.any():
            continue
        c, vv = cols[m], vs[m]
        cur = out[c]
        # min per column among this segment's samples
        order = np.lexsort((vv, c))
        c_s, v_s = c[order], vv[order]
        first = np.concatenate([[True], c_s[1:] != c_s[:-1]])
        c_f, v_f = c_s[first], v_s[first]
        out[c_f] = np.where(np.isnan(out[c_f]), v_f, np.minimum(out[c_f], v_f))
    return out


def horizon_line(cam: Camera, n: int = 721):
    """Image polyline of the mathematical horizon (el = 0) -- a handy check for pitch/roll."""
    az = np.linspace(0, 360, n)
    return project_skyline(cam, az, np.zeros_like(az))
