"""Overlay rendering: perspective terrain layers, skyline line and peak labels on a photo or a blank sky.

Drawing is done with matplotlib's object API (no pyplot, headless-safe) in IMAGE PIXEL coordinates of the full-resolution
photo, so every coordinate printed anywhere refers to the same pixel grid. ``max_px`` only scales the output size.
"""
from __future__ import annotations

import io

import numpy as np

from ..projection import Camera, in_image, project_az_el, project_skyline, skyline_columns
from .labeled import distance_colors, ensure_japanese_font, fmt_label


# ------------------------------------------------------------------ terrain layers in perspective
def render_layers_rgba(cam: Camera, az_deg, band_elev_deg, *, colors=None, scale: float = 1.0, max_px: int | None = None):
    """Filled terrain silhouettes (far -> near) as an RGBA uint8 array (H, W, 4); transparent where nothing is drawn.

    band_elev_deg: (n_bands, N) maximum elevation angle per distance band (NaN = no data), near band first.
    ``scale`` or ``max_px`` renders at reduced resolution (intrinsics are scaled, geometry unchanged)."""
    K = cam.intrinsics
    if max_px:
        scale = min(1.0, max_px / max(K.image_width, K.image_height))
    if scale != 1.0:
        K = K.resized(max(1, round(K.image_width * scale)), max(1, round(K.image_height * scale)))
        cam = cam.with_intrinsics(K)
    W, H = K.image_width, K.image_height
    n = band_elev_deg.shape[0]
    cols = colors or distance_colors(n)
    out = np.zeros((H, W, 4), dtype=np.uint8)
    rows = np.arange(H)[:, None]
    for i in range(n - 1, -1, -1):                    # far first, near drawn on top
        v = skyline_columns(cam, az_deg, band_elev_deg[i])
        ok = np.isfinite(v)
        if not ok.any():
            continue
        mask = (rows >= np.ceil(np.where(ok, v, H + 1))[None, :] - 0.5) & ok[None, :]
        rgb = (np.array(cols[i][:3]) * 255).astype(np.uint8)
        out[mask] = np.array([*rgb, 255], dtype=np.uint8)
    return out


# ------------------------------------------------------------------ peaks
def project_peaks(cam: Camera, peaks, *, statuses=("visible", "undetermined"), margin_px: float = 0.0):
    """Peaks (dicts with azimuth_deg, elevation_deg, status, ...) -> those inside the image with pixel positions u, v."""
    out = []
    for p in peaks:
        if statuses is not None and p.get("status") not in statuses:
            continue
        u, v, z, ok = project_az_el(cam, p["azimuth_deg"], p["elevation_deg"])
        if not bool(ok) or not bool(in_image(cam, u, v, margin_px)):
            continue
        out.append({**p, "u": float(u), "v": float(v)})
    return out


def _place_labels(fig, ax, items, *, font_px, max_levels=7, pad_px=3, fontname=None, color="white", halo=None,
                  line_color="white", line_alpha=0.7):
    """Greedy label placement above the marker (levels stack upward); items sorted by priority.
    Returns the list of placed items (with 'label_level'); unplaceable ones are dropped (listed in 'dropped')."""
    import matplotlib.patheffects as pe
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes, placed, dropped = [], [], []
    fs = font_px * 72.0 / fig.dpi
    for it in items:
        x_px, y_px = ax.transData.transform((it["u"], it["v"]))
        ok = False
        for lev in range(max_levels):
            dy = font_px * 1.0 + lev * font_px * 2.6
            tx, ty = ax.transData.inverted().transform((x_px, y_px + dy))
            t = ax.text(tx, ty, it["_text"], ha="center", va="bottom", fontsize=fs, color=color, zorder=6,
                        linespacing=1.15, **({"fontname": fontname} if fontname else {}))
            if halo:
                t.set_path_effects([pe.withStroke(linewidth=fs * 0.28, foreground=halo)])
            bb = t.get_window_extent(r)
            x0, y0, x1, y1 = bb.x0 - pad_px, bb.y0 - pad_px, bb.x1 + pad_px, bb.y1 + pad_px
            a = ax.bbox
            inside = x0 >= a.x0 and x1 <= a.x1 and y1 <= a.y1 and y0 >= a.y0
            lead = (x_px - 2.0, y_px + font_px * 0.45, x_px + 2.0, y0)        # leader line occupies a thin box too
            clash = any(not (x1 < b[0] or x0 > b[2] or y1 < b[1] or y0 > b[3]) for b in boxes) or \
                any(not (lead[2] < b[0] or lead[0] > b[2] or lead[3] < b[1] or lead[1] > b[3]) for b in boxes)
            if inside and not clash:
                boxes.append((x0, y0, x1, y1)); boxes.append(lead)
                sx, sy = ax.transData.inverted().transform((x_px, y_px + font_px * 0.45))
                ln, = ax.plot([it["u"], tx], [sy, ty], lw=max(0.5, fs * 0.05), color=line_color,
                              alpha=line_alpha, zorder=5, solid_capstyle="round")
                if halo:
                    ln.set_path_effects([pe.withStroke(linewidth=max(0.5, fs * 0.05) + 1.2, foreground=halo, alpha=0.5)])
                placed.append({k: v for k, v in it.items() if not k.startswith("_")} | {"label_level": lev, "box_px": (float(x0), float(y0), float(x1), float(y1))})
                ok = True
                break
            t.remove()
        if not ok:
            dropped.append({k: v for k, v in it.items() if not k.startswith("_")})
    return placed, dropped


def render_overlay(photo, cam: Camera, az_deg=None, el_deg=None, peaks=(), *, layers=None, sky_color="#ffd23f",
                   sky_width_px=None, sky_alpha=0.95, layer_alpha=0.0, show_names=True, show_elev=True,
                   show_dist=True, show_markers=True, max_labels=30, max_px=1600, background="#dbe6f0",
                   title=None, attribution=None, extra_lines=(), font_px=None, return_info=False):
    """Compose the overlay figure.

    photo   : PIL image / (H, W, 3) array with the camera image's aspect (may be a down-scaled preview), or None for a blank sky.
    az/el   : skyline (elevation per azimuth) drawn as a thin line. layers: (az, band_elev) to also fill terrain bands.
    peaks   : dicts as produced by pipeline.labeled_panorama; only visible/undetermined peaks inside the image are shown.
    extra_lines : list of (az, el, color, width_px, linestyle) additional skylines (e.g. detected vs predicted).
    Returns a matplotlib Figure (and an info dict when return_info)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    K = cam.intrinsics
    W, H = K.image_width, K.image_height
    scale = min(1.0, max_px / max(W, H)) if max_px else 1.0
    out_w, out_h = max(1, round(W * scale)), max(1, round(H * scale))
    dpi = 100
    fig = Figure(figsize=(out_w / dpi, out_h / dpi), dpi=dpi)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-0.5, W - 0.5); ax.set_ylim(H - 0.5, -0.5); ax.axis("off")
    if photo is not None:
        arr = np.asarray(photo)
        if abs(arr.shape[1] / arr.shape[0] - W / H) > 0.01 * W / H:     # a down-scaled preview of the same image is fine
            raise ValueError(f"photo aspect {arr.shape[1]}x{arr.shape[0]} does not match camera image {W}x{H}")
        ax.imshow(arr, extent=(-0.5, W - 0.5, H - 0.5, -0.5), interpolation="bilinear", zorder=0)
    else:
        ax.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle((-0.5, -0.5), W, H, color=background, zorder=0))
    if layers is not None and (photo is None or layer_alpha > 0):
        az_l, band = layers
        rgba = render_layers_rgba(cam, az_l, band, max_px=max_px)
        if photo is not None:
            rgba[..., 3] = (rgba[..., 3] * layer_alpha).astype(np.uint8)
        ax.imshow(rgba, extent=(-0.5, W - 0.5, H - 0.5, -0.5), interpolation="nearest", zorder=1)
    lw_pt = (sky_width_px if sky_width_px else max(1.2, out_w / 900.0)) * 72.0 / dpi
    if az_deg is not None:
        for us, vs in project_skyline(cam, az_deg, el_deg)["segments"]:
            ax.plot(us, vs, color="black", lw=lw_pt * 1.9, alpha=0.30 * sky_alpha, zorder=3, solid_capstyle="round")
            ax.plot(us, vs, color=sky_color, lw=lw_pt, alpha=sky_alpha, zorder=4, solid_capstyle="round")
    for az2, el2, col, w2, ls in extra_lines:
        for us, vs in project_skyline(cam, az2, el2)["segments"]:
            ax.plot(us, vs, color=col, lw=w2 * 72.0 / dpi, ls=ls, zorder=4)
    placed, dropped = [], []
    font = font_px or out_w / 80.0
    if peaks is not None and len(peaks):
        pj = project_peaks(cam, peaks)
        pj.sort(key=lambda p: (-(p.get("elevation_m") or 0), p.get("distance_m", 0)))
        pj = pj[:max_labels]
        name = ensure_japanese_font(verbose=False)
        for p in pj:
            p["_text"] = fmt_label(p, show_names, show_elev, show_dist)
            if show_markers:
                hollow = p.get("status") == "undetermined"
                ax.plot([p["u"]], [p["v"]], marker="o", ms=max(3.0, out_w / 330.0), mfc="none" if hollow else "white",
                        mec="black" if not hollow else "white", mew=0.9, zorder=7, alpha=0.95)
        if show_names or show_elev or show_dist:
            placed, dropped = _place_labels(fig, ax, pj, font_px=font,
                                            fontname=name, halo="#00000099")
    if title:
        ax.text(0.01, 0.99, title, transform=ax.transAxes, va="top", ha="left", color="white", fontsize=font * 0.8 * 72 / dpi,
                bbox=dict(boxstyle="round,pad=0.3", fc="#00000066", ec="none"), zorder=8)
    if attribution:
        ax.text(0.995, 0.005, attribution, transform=ax.transAxes, va="bottom", ha="right", color="white",
                fontsize=font * 0.6 * 72 / dpi, alpha=0.85, zorder=8)
    info = dict(labels_placed=placed, labels_dropped=dropped, size=(out_w, out_h))
    return (fig, info) if return_info else fig


def figure_to_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=fig.dpi)
    return buf.getvalue()


def figure_to_array(fig) -> np.ndarray:
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()
