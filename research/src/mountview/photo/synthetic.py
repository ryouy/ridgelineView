"""Synthetic test photos rendered from terrain with a KNOWN camera.

IMPORTANT: these images are generated from the same DEM-derived terrain that the algorithms later predict.
Results obtained on them verify the *algorithms* (recovery of a known pose under controlled disturbances); they say
nothing about accuracy on real photographs and must always be reported as synthetic.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from ..projection import Camera, skyline_columns
from ..rendering.overlay import render_layers_rgba

SKY_TOP = np.array([96, 145, 214], dtype=float)
SKY_HORIZON = np.array([206, 224, 242], dtype=float)


def _lowfreq_noise(h, w, scale, rng):
    gh, gw = max(2, h // scale), max(2, w // scale)
    g = rng.standard_normal((gh, gw))
    im = Image.fromarray(((g - g.min()) / (np.ptp(g) + 1e-9) * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    return np.asarray(im, dtype=float) / 255.0


def render_synthetic_photo(cam: Camera, az_deg, band_elev_deg, max_elev_deg, *, seed: int = 0, noise_sigma: float = 2.5,
                           clouds: int = 0, cloud_size_frac: float = 0.18, pole: bool = False, wire: bool = False,
                           blur_px: float = 0.8, haze: float = 0.55):
    """Returns (PIL RGB image, truth dict).

    truth: skyline_v (per-column v of the true sky/terrain boundary, NaN if none), uncertain_x_ranges (columns hidden
    by clouds/poles that a human annotator would exclude), camera (dict)."""
    rng = np.random.default_rng(seed)
    K = cam.intrinsics
    W, H = K.image_width, K.image_height
    rows = np.linspace(0, 1, H)[:, None, None]
    sky = SKY_TOP * (1 - rows) + SKY_HORIZON * rows
    img = np.broadcast_to(sky, (H, W, 3)).copy()
    layers = render_layers_rgba(cam, az_deg, band_elev_deg)
    # colour from the layer grey value (distance_colors: near dark ... far light): near = dark green-grey, far = bluish haze
    alpha = layers[..., 3] > 0
    grey = layers[..., 0].astype(float) / 255.0            # distance_colors: near dark .. far light
    near_c = np.array([46, 62, 52], dtype=float); far_c = np.array([150, 170, 195], dtype=float)
    t = np.clip((grey - 0.18) / 0.75, 0, 1)[..., None] ** 0.9
    col = near_c * (1 - t) + far_c * t
    col = col * (1 - haze * t) + SKY_HORIZON * (haze * t)
    tex = _lowfreq_noise(H, W, 24, rng)[..., None] * 0.35 + _lowfreq_noise(H, W, 6, rng)[..., None] * 0.2
    col = col * (0.85 + tex)
    img[alpha] = col[alpha]
    truth_v = skyline_columns(cam, az_deg, max_elev_deg)
    uncertain = []
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    arr = np.asarray(pil, dtype=float)
    yy, xx = np.mgrid[0:H, 0:W]
    for _ in range(int(clouds)):
        finite = np.where(np.isfinite(truth_v))[0]
        cx0 = rng.choice(finite) if finite.size else rng.integers(0, W)
        cy0 = (truth_v[cx0] if np.isfinite(truth_v[cx0]) else H * 0.4) + rng.uniform(-0.04, 0.02) * H
        rx, ry = cloud_size_frac * W * rng.uniform(0.6, 1.0), cloud_size_frac * W * 0.35 * rng.uniform(0.7, 1.0)
        m = np.exp(-(((xx - cx0) / rx) ** 2 + ((yy - cy0) / ry) ** 2) * 1.6)
        m = np.clip(m * (0.8 + 0.4 * _lowfreq_noise(H, W, 18, rng)), 0, 1)[..., None]
        arr = arr * (1 - 0.92 * m) + np.array([246, 246, 248.0]) * 0.92 * m
        uncertain.append([float(max(0, cx0 - rx * 0.8)), float(min(W - 1, cx0 + rx * 0.8))])
    if pole:
        x0 = int(rng.uniform(0.2, 0.8) * W); wd = max(2, W // 250)
        arr[:, x0:x0 + wd, :] = np.array([40, 36, 34.0])
        uncertain.append([float(x0 - 2), float(x0 + wd + 2)])
    if wire:
        y0 = int(rng.uniform(0.15, 0.3) * H)
        sag = (0.02 * H) * (1 - ((np.arange(W) - W / 2) / (W / 2)) ** 2)
        for x in range(W):
            y = int(y0 + (0.02 * H) - sag[x]); arr[max(0, y):y + max(1, H // 900), x, :] = np.array([50, 50, 55.0])
    if noise_sigma:
        arr = arr + rng.normal(0, noise_sigma, arr.shape)
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if blur_px:
        out = out.filter(ImageFilter.GaussianBlur(blur_px))
    return out, dict(skyline_v=truth_v, uncertain_x_ranges=uncertain, camera=cam.to_dict(), synthetic=True)
