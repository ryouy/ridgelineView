"""Classical skyline detectors + optional semantic-segmentation backend, with a common output format.

Common format (``SkylineDetection``): one entry per image column x = 0..W-1 of the (upright, full-resolution) image:
    y (float, pixel-centre convention, NaN where nothing was detected), confidence in [0,1], valid (bool).
JSON schema v1: {"schema_version":1, "image_width", "image_height", "method", "points":[{"x","y","confidence","valid"},...]}.

Every detector works on a down-scaled copy (``max_width``) and maps results back to full-resolution coordinates.
Detectors never invent a skyline: columns without sufficient evidence stay invalid (NaN) instead of being interpolated.

Known failure modes (not solved): clouds touching the ridge, snow/haze with sky-like colour, dense trees on the ridge,
buildings and poles crossing the skyline, strong lens flare. Low-confidence columns are expected in those regions.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

SCHEMA_VERSION = 1


@dataclass
class SkylineDetection:
    method: str
    width: int
    height: int
    y: np.ndarray
    confidence: np.ndarray
    valid: np.ndarray
    seconds: float = 0.0
    meta: dict = field(default_factory=dict)

    @property
    def coverage(self) -> float:
        return float(self.valid.mean())

    def to_points(self):
        return [dict(x=int(i), y=None if not np.isfinite(self.y[i]) else float(self.y[i]), confidence=float(self.confidence[i]), valid=bool(self.valid[i]))
                for i in range(self.width)]

    def to_dict(self):
        return dict(schema_version=SCHEMA_VERSION, image_width=self.width, image_height=self.height, method=self.method,
                    seconds=self.seconds, meta=self.meta, points=self.to_points())

    def masked(self, min_confidence: float = 0.0):
        """Column array with NaN wherever invalid or below ``min_confidence``."""
        return np.where(self.valid & (self.confidence >= min_confidence), self.y, np.nan)


def save_detection(det: SkylineDetection, path):
    Path(path).write_text(json.dumps(det.to_dict(), ensure_ascii=False))


def load_detection(path) -> SkylineDetection:
    d = json.loads(Path(path).read_text())
    if d.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported skyline schema")
    pts = d["points"]
    y = np.array([np.nan if p["y"] is None else p["y"] for p in pts], dtype=float)
    return SkylineDetection(d["method"], d["image_width"], d["image_height"], y, np.array([p["confidence"] for p in pts], dtype=float),
                            np.array([p["valid"] for p in pts], dtype=bool), d.get("seconds", 0.0), d.get("meta", {}))


def detection_from_annotation(ann, width=None) -> SkylineDetection:
    """Human annotation (evaluation.annotations) -> the same format (confidence 1 where annotated, invalid in uncertain ranges)."""
    from ..evaluation.annotations import skyline_to_columns
    w = int(width or ann.image_width_px)
    y = skyline_to_columns(ann, w)
    v = np.isfinite(y)
    return SkylineDetection("human_annotation", w, ann.image_height_px, y, v.astype(float), v, 0.0, {"annotator": ann.annotator})


# ------------------------------------------------------------------ preprocessing
def _prepare(img, max_width):
    rgb = np.asarray(img.convert("RGB") if hasattr(img, "convert") else img)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("expected an RGB image")
    H, W = rgb.shape[:2]
    s = min(1.0, max_width / W)
    if s < 1.0:
        rgb_s = cv2.resize(rgb, (max(8, round(W * s)), max(8, round(H * s))), interpolation=cv2.INTER_AREA)
    else:
        rgb_s = rgb
    return rgb, rgb_s, W, H, rgb_s.shape[1] / W, rgb_s.shape[0] / H


def _finish(method, y_s, conf_s, W, H, sx, sy, t0, meta=None, min_conf=0.3):
    """Map per-small-column results to full-resolution columns."""
    ws = y_s.size
    xs = (np.arange(W) + 0.5) * sx - 0.5                       # full column -> small column coordinate
    ok_s = np.isfinite(y_s)
    idx = np.clip(np.rint(xs).astype(int), 0, ws - 1)
    y = np.where(ok_s[idx], (y_s[idx] + 0.5) / sy - 0.5, np.nan)
    conf = np.where(ok_s[idx], conf_s[idx], 0.0)
    valid = np.isfinite(y) & (conf >= min_conf) & (y > 1.5) & (y < H - 2.5)
    return SkylineDetection(method, W, H, np.where(valid, y, np.nan), np.where(valid, conf, 0.0), valid, time.perf_counter() - t0, meta or {})


def _first_run(mask, min_thickness):
    """Per column: first row where `mask` (non-sky) holds for at least min_thickness consecutive rows; NaN if none."""
    H, W = mask.shape
    m = mask.astype(np.uint8)
    run = m.copy()
    for k in range(1, min_thickness):
        run[: H - k] &= m[k:]
        run[H - k:] = 0
    has = run.any(axis=0)
    first = np.argmax(run > 0, axis=0).astype(float)
    return np.where(has, first, np.nan)


# ------------------------------------------------------------------ sky model (colour)
def _lab(rgb_s):
    return cv2.cvtColor(rgb_s, cv2.COLOR_RGB2LAB).astype(np.float32)


def sky_distance(rgb_s, init_frac=0.06, iterations=5, tau_floor=8.0):
    """Lab distance of every pixel to a per-row quadratic sky-colour model fitted on the sky region, plus the sky mask.
    The model is initialised on the top rows and refitted on the region currently believed to be sky (the connected region
    touching the top), so the sky gradient toward the horizon is followed gradually."""
    lab = _lab(rgb_s)
    H, W = lab.shape[:2]
    rows_all = np.arange(H, dtype=np.float64)
    top_n = max(2, int(H * init_frac))
    mask = np.zeros((H, W), bool); mask[:top_n] = True
    d = None; tau = tau_floor
    for it in range(iterations + 1):
        cnt = mask.sum(axis=1)
        rows = np.flatnonzero(cnt >= max(3, 0.02 * W))
        if rows.size < 3:
            rows = np.arange(top_n)
        mean_rows = np.empty((rows.size, 3))
        for i, r in enumerate(rows):
            sel = lab[r][mask[r]] if mask[r].any() else lab[r]
            mean_rows[i] = np.median(sel, axis=0)
        deg = 2 if rows.size >= 12 else 1
        coef = [np.polyfit(rows.astype(float), mean_rows[:, c], deg, w=np.sqrt(cnt[rows].astype(float) + 1)) for c in range(3)]
        model = np.stack([np.polyval(coef[c], rows_all) for c in range(3)], axis=1)           # (H, 3)
        d = np.linalg.norm(lab - model[:, None, :], axis=2)
        res = d[mask]
        tau = max(tau_floor, float(np.median(res) + 4.0 * 1.4826 * np.median(np.abs(res - np.median(res)))))
        cand = (d < tau).astype(np.uint8)
        k_v, k_h = max(3, int(0.012 * H) | 1), max(3, int(0.012 * W) | 1)          # fill thin wires (horizontal) and poles (vertical)
        cand = cv2.morphologyEx(cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((k_v, 1), np.uint8)), cv2.MORPH_CLOSE, np.ones((1, k_h), np.uint8)).astype(bool)
        lbl, _ = ndi.label(cand)
        top_labels = np.unique(lbl[:top_n, :]); top_labels = top_labels[top_labels > 0]
        new_mask = np.isin(lbl, top_labels)
        if it > 0 and (new_mask != mask).mean() < 1e-3:
            mask = new_mask
            break
        mask = new_mask
    return d.astype(np.float32), float(tau), mask


# ------------------------------------------------------------------ detectors
def detect_color_otsu(img, max_width=800, min_thickness=4):
    """Sky = pixels close to the fitted sky-colour model (adaptive threshold); skyline = first non-sky run per column."""
    t0 = time.perf_counter(); rgb, rs, W, H, sx, sy = _prepare(img, max_width)
    d, tau, sky = sky_distance(rs)
    non = ~sky
    non = cv2.morphologyEx(non.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 1), np.uint8)).astype(bool)       # thin horizontal wires
    y = _first_run(non, min_thickness)
    conf = _confidence_from_contrast(_lab(rs), y)
    return _finish("color_otsu", y, conf, W, H, sx, sy, t0, dict(tau=tau))


def detect_hsv(img, max_width=800, min_thickness=4):
    """Rule-based sky in HSV: blue-ish hue with enough saturation, or bright & unsaturated (overcast/cloud), connected to the top."""
    t0 = time.perf_counter(); rgb, rs, W, H, sx, sy = _prepare(img, max_width)
    hsv = cv2.cvtColor(rs, cv2.COLOR_RGB2HSV).astype(np.float32)
    h, s, v = hsv[..., 0] * 2.0, hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    blue = (h > 180) & (h < 260) & (s > 0.10) & (v > 0.35)
    white = (s < 0.22) & (v > 0.78)
    cand = blue | white
    lbl, _ = ndi.label(cand)
    top = np.unique(lbl[: max(2, int(0.06 * rs.shape[0])), :]); top = top[top > 0]
    sky = np.isin(lbl, top)
    non = cv2.morphologyEx((~sky).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 1), np.uint8)).astype(bool)
    y = _first_run(non, min_thickness)
    return _finish("hsv", y, _confidence_from_contrast(_lab(rs), y), W, H, sx, sy, t0)


def _edge_strength(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.abs(gy), np.hypot(gx, gy)


def detect_canny(img, max_width=800, sigma=1.5, low=None, high=None, min_thickness=3):
    """Canny edges; per column the first edge below the top that has a vertical run of non-edge sky above it."""
    t0 = time.perf_counter(); rgb, rs, W, H, sx, sy = _prepare(img, max_width)
    gray = cv2.GaussianBlur(cv2.cvtColor(rs, cv2.COLOR_RGB2GRAY), (0, 0), sigma)
    med = float(np.median(gray))
    lo = low if low is not None else max(5, 0.5 * max(med * 0.3, 20)); hi = high if high is not None else 2.5 * lo
    edges = cv2.Canny(gray, lo, hi)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
    ys = np.full(rs.shape[1], np.nan)
    for x in range(rs.shape[1]):
        r = np.flatnonzero(edges[:, x])
        r = r[r > 2]
        if r.size:
            ys[x] = r[0]
    # remove isolated detections (wires/poles): keep those supported by neighbours within a few pixels
    med_f = ndi.median_filter(np.where(np.isnan(ys), -1.0, ys), size=15)
    ok = np.isfinite(ys) & (np.abs(ys - med_f) < 0.04 * rs.shape[0]) & (med_f >= 0)
    ys = np.where(ok, ys, np.nan)
    return _finish("canny", ys, _confidence_from_contrast(_lab(rs), ys), W, H, sx, sy, t0, dict(low=lo, high=hi))


def _viterbi_rows(E, lam, max_jump):
    """Minimum-cost row path over columns with L1 smoothness lam*|dy| (|dy| <= max_jump). E: (H+1, W)."""
    Hp, W = E.shape
    ys = np.arange(Hp, dtype=np.float64)
    cost = E[:, 0].astype(np.float64).copy()
    back = np.zeros((Hp, W), dtype=np.int32)
    for x in range(1, W):
        fwd = lam * ys + np.minimum.accumulate(cost - lam * ys)
        bwd = (-lam * ys + np.minimum.accumulate((cost + lam * ys)[::-1])[::-1])
        cand = np.minimum(fwd, bwd)
        # argmin tracking via explicit search window (max_jump keeps this cheap)
        lo = np.clip(np.arange(Hp) - max_jump, 0, Hp - 1)
        best = np.empty(Hp)
        arg = np.empty(Hp, dtype=np.int32)
        pen = lam * np.abs(np.arange(-max_jump, max_jump + 1))
        padded = np.pad(cost, (max_jump, max_jump), constant_values=np.inf)
        win = np.lib.stride_tricks.sliding_window_view(padded, 2 * max_jump + 1) + pen[None, :]
        k = np.argmin(win, axis=1)
        arg = (np.arange(Hp) + k - max_jump).astype(np.int32)
        best = win[np.arange(Hp), k]
        cost = best + E[:, x]
        back[:, x] = arg
    path = np.empty(W, dtype=np.int32)
    path[-1] = int(np.argmin(cost))
    for x in range(W - 1, 0, -1):
        path[x - 1] = back[path[x], x]
    return path


def _region_energy(p_sky, edge=None, mu=0.0):
    """E(x, y) for a skyline at row y: sum_{rows<y}(1-p_sky) + sum_{rows>=y} p_sky  (+ optional -mu*edge)."""
    H, W = p_sky.shape
    non = 1.0 - p_sky
    above = np.vstack([np.zeros((1, W)), np.cumsum(non, axis=0)])           # (H+1, W): rows < y
    below_total = np.cumsum(p_sky[::-1], axis=0)[::-1]
    below = np.vstack([below_total, np.zeros((1, W))])                      # rows >= y
    E = above + below
    if edge is not None and mu:
        E[:H] -= mu * edge
    return E


def detect_region_dp(img, max_width=640, lam=0.6, smooth_px=None, min_conf=0.3):
    """Region (step-edge) energy over a soft sky probability + dynamic programming for a continuous skyline.
    Columns whose best path is not clearly better than alternatives, or that touch the top/bottom, are invalid."""
    t0 = time.perf_counter(); rgb, rs, W, H, sx, sy = _prepare(img, max_width); hs = rs.shape[0]
    d, tau, sky = sky_distance(rs)
    p = np.exp(-0.5 * (d / (0.8 * tau)) ** 2)
    p = np.where(sky, np.maximum(p, 0.9), p * 0.6)                          # pixels connected to the top are sky
    gray = cv2.GaussianBlur(cv2.cvtColor(rs, cv2.COLOR_RGB2GRAY), (0, 0), 1.0).astype(np.float32)
    gy, _ = _edge_strength(gray)
    edge = gy / (np.percentile(gy, 99) + 1e-6)
    E = _region_energy(p, np.clip(edge, 0, 1), mu=1.5)
    ws = rs.shape[1]
    path = _viterbi_rows(E, lam=lam, max_jump=max(2, int(0.04 * hs)))
    y_s = path.astype(float)
    # confidence: energy advantage of the chosen row over the best row at least `gap` rows away + local colour contrast
    gap = max(4, int(0.03 * hs))
    Ei = E[path, np.arange(ws)]
    cols = np.arange(ws)
    cm_top = np.minimum.accumulate(E, axis=0)                      # min over rows <= r, per column
    cm_bot = np.minimum.accumulate(E[::-1], axis=0)[::-1]          # min over rows >= r
    up = np.where(path - gap >= 0, cm_top[np.clip(path - gap, 0, E.shape[0] - 1), cols], np.inf)
    dn = np.where(path + gap < E.shape[0], cm_bot[np.clip(path + gap, 0, E.shape[0] - 1), cols], np.inf)
    far = np.minimum(up, dn)
    far = np.where(np.isfinite(far), far, Ei + 0.04 * hs)
    margin = np.clip((far - Ei) / (0.04 * hs + 1e-6), 0, 1)
    conf = np.sqrt(margin * _confidence_from_contrast(_lab(rs), y_s)) 
    touches = (path <= 1) | (path >= hs - 2)
    y_s[touches] = np.nan
    return _finish("region_dp", y_s, np.where(touches, 0.0, conf), W, H, sx, sy, t0, dict(tau=tau, lam=lam), min_conf=min_conf)


def detect_sobel_dp(img, max_width=640, lam=0.4):
    """Vertical Sobel gradient only (no colour sky model): DP path through strong dark/bright transitions, preferring the top-most."""
    t0 = time.perf_counter(); rgb, rs, W, H, sx, sy = _prepare(img, max_width); hs = rs.shape[0]
    gray = cv2.GaussianBlur(cv2.cvtColor(rs, cv2.COLOR_RGB2GRAY), (0, 0), 1.2).astype(np.float32)
    gy, _ = _edge_strength(gray)
    g = gy / (np.percentile(gy, 99.5) + 1e-6)
    E = np.zeros((hs + 1, rs.shape[1])); E[:hs] = -np.clip(g, 0, 1) + 0.0008 * np.arange(hs)[:, None]    # tiny top-most prior
    path = _viterbi_rows(E, lam=lam, max_jump=max(2, int(0.04 * hs)))
    y_s = path.astype(float)
    strength = g[np.minimum(path, hs - 1), np.arange(rs.shape[1])]
    conf = np.clip(strength * _confidence_from_contrast(_lab(rs), y_s) ** 0.5, 0, 1)
    y_s[(path <= 1) | (path >= hs - 2)] = np.nan
    return _finish("sobel_dp", y_s, conf, W, H, sx, sy, t0, min_conf=0.25)


def _confidence_from_contrast(lab, y, band=4, gap=2):
    """Per column: colour contrast (Lab distance) between rows just above and just below the detected row -> [0, 1]."""
    H, W = lab.shape[:2]
    out = np.zeros(W)
    for x in range(W):
        if not np.isfinite(y[x]):
            continue
        r = int(round(y[x]))
        a0, a1 = max(0, r - gap - band), max(0, r - gap)
        b0, b1 = min(H, r + gap), min(H, r + gap + band)
        if a1 <= a0 or b1 <= b0:
            continue
        out[x] = np.linalg.norm(lab[a0:a1, x].mean(axis=0) - lab[b0:b1, x].mean(axis=0))
    return np.clip(out / 18.0, 0, 1)


# ------------------------------------------------------------------ semantic segmentation (optional backend)
class BackendUnavailable(RuntimeError):
    pass


_SEG_CACHE: dict = {}


def segformer_model_info(model_id="nvidia/segformer-b0-finetuned-ade-512-512"):
    """Parameter count and in-memory FP32 weight size (MB) of the loaded model (loads it if needed)."""
    model, _, _ = _load_segformer(model_id)
    n = sum(p.numel() for p in model.parameters())
    return dict(model_id=model_id, parameters=int(n), fp32_megabytes=n * 4 / 1e6)


def _load_segformer(model_id):
    if model_id not in _SEG_CACHE:
        try:
            import torch
            from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
        except Exception as e:  # pragma: no cover
            raise BackendUnavailable(f"torch/transformers not available: {e}")
        t0 = time.perf_counter()
        proc = AutoImageProcessor.from_pretrained(model_id)
        model = SegformerForSemanticSegmentation.from_pretrained(model_id).eval()
        _SEG_CACHE[model_id] = (model, proc, time.perf_counter() - t0)
    return _SEG_CACHE[model_id]


def detect_segformer(img, max_width=640, model_id="nvidia/segformer-b0-finetuned-ade-512-512", sky_label="sky", min_thickness=4, min_conf=0.3):
    """Semantic segmentation with a pre-trained SegFormer (ADE20K has a 'sky' class). Needs ``torch`` and ``transformers``;
    weights are downloaded on first use. Runs on CPU by default.

    LICENCE WARNING: NVIDIA's SegFormer repository is under the "NVIDIA Source Code License for SegFormer" whose section 3.3
    limits use to NON-COMMERCIAL (research / evaluation) purposes; the Hugging Face model card says only ``license: other``.
    Treat these weights as NOT usable in a commercial app unless NVIDIA's terms are confirmed otherwise.

    The model is cached in-process; ``meta['model_load_seconds']`` is reported separately from ``seconds`` (inference only
    plus the post-processing common to all detectors). Core ML conversion for iOS is NOT tested here."""
    import torch
    model, proc, load_s = _load_segformer(model_id)
    t0 = time.perf_counter(); rgb, rs, W, H, sx, sy = _prepare(img, max_width)
    from PIL import Image as _I
    with torch.no_grad():
        inp = proc(images=_I.fromarray(rs), return_tensors="pt"); logits = model(**inp).logits
        up = torch.nn.functional.interpolate(logits, size=rs.shape[:2], mode="bilinear", align_corners=False)
        prob = torch.softmax(up, dim=1)[0].numpy()
    sky_idx = [i for i, n in model.config.id2label.items() if str(n).lower() == sky_label][0]
    p_sky = prob[int(sky_idx)]
    non = p_sky < 0.5
    non = cv2.morphologyEx(non.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 1), np.uint8)).astype(bool)
    y = _first_run(non, min_thickness)
    cols = np.arange(rs.shape[1])
    yi = np.clip(np.nan_to_num(y).astype(int), 0, rs.shape[0] - 1)
    conf = np.where(np.isfinite(y), np.clip(np.abs(p_sky[yi, cols] - 0.5) * 2 * 0.6 + 0.4 * _confidence_from_contrast(_lab(rs), y), 0, 1), 0.0)
    return _finish("segformer", y, conf, W, H, sx, sy, t0, dict(model=model_id, model_load_seconds=load_s, sky_probability_at_boundary=float(np.nanmean(p_sky[yi, cols][np.isfinite(y)])) if np.isfinite(y).any() else None), min_conf=min_conf)


DETECTORS = {"canny": detect_canny, "sobel_dp": detect_sobel_dp, "color_otsu": detect_color_otsu, "hsv": detect_hsv, "region_dp": detect_region_dp}
