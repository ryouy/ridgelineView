"""Minimal labelled mountain panorama (matplotlib static + plotly interactive).

Drawing rules (spec 12.2-12.4, 13.2):
* light background, thin smooth skyline, distance-dependent tone (far = light, near = dark)
* labels placed at the exact summit azimuth/elevation, with a leader line, name / elevation / distance
* greedy overlap avoidance in pixel space, priority by elevation angle and nearness; labels that do not
  fit are dropped (never overlapped)
* occluded peaks are hidden unless ``show_occluded`` is set (then drawn faint, dashed)

Angles: azimuth clockwise from true north; the view is centred on ``center_az`` with horizontal field of
view ``fov_deg``. The vertical axis is elevation angle (degrees) and is NOT drawn equal-angle unless
``equal_angle=True`` (mountains are usually flat in a true-scale panorama).
"""
from __future__ import annotations

import platform
import subprocess
import sys

import numpy as np

_CJK_CANDIDATES = ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "Noto Sans CJK JP", "Noto Sans JP", "IPAexGothic",
                   "IPAGothic", "TakaoGothic", "Yu Gothic", "Meiryo", "MS Gothic", "AppleGothic"]


FONT_URLS = ("https://cdn.jsdelivr.net/gh/notofonts/noto-cjk@main/Sans/SubsetOTF/JP/NotoSansJP-Regular.otf",
             "https://raw.githubusercontent.com/googlefonts/noto-cjk/main/Sans/SubsetOTF/JP/NotoSansJP-Regular.otf")
_FONT_STATE = {"name": None, "path": None}


def _font_cache_file():
    from pathlib import Path
    return Path.home() / ".cache" / "mountview" / "fonts" / "NotoSansJP-Regular.otf"


def _download_font(verbose=True):
    """Fetch Noto Sans JP (SIL OFL, ~4.5 MB) once into ~/.cache/mountview/fonts. Returns the path or None."""
    import urllib.request
    f = _font_cache_file()
    if f.exists() and f.stat().st_size > 1_000_000:
        return f
    f.parent.mkdir(parents=True, exist_ok=True)
    for url in FONT_URLS:
        try:
            data = urllib.request.urlopen(url, timeout=30).read()
            if len(data) > 1_000_000:
                f.write_bytes(data)
                return f
        except Exception as e:  # pragma: no cover
            if verbose:
                print("font download failed:", url, type(e).__name__)
    return None


def ensure_japanese_font(verbose=True, download=True):
    """Make Japanese text render everywhere (matplotlib AND PIL).

    Order: (1) an installed CJK font, (2) Noto Sans JP downloaded once to ~/.cache/mountview/fonts and registered with
    matplotlib (works in Colab without apt), (3) apt ``fonts-noto-cjk`` in Colab/Debian. Returns the matplotlib family name,
    or None (then Japanese would render as boxes). The font file path for PIL is available via ``japanese_font_path()``."""
    import matplotlib
    from matplotlib import font_manager as fm

    def find():
        names = {f.name for f in fm.fontManager.ttflist}
        return next((c for c in _CJK_CANDIDATES if c in names), None)

    name = find()
    if name is None and download:
        f = _download_font(verbose)
        if f is not None:
            try:
                fm.fontManager.addfont(str(f))
                name = fm.FontProperties(fname=str(f)).get_name()
                _FONT_STATE["path"] = str(f)
            except Exception as e:  # pragma: no cover
                if verbose:
                    print("could not register the downloaded font:", e)
    if name is None and "google.colab" in sys.modules and platform.system() == "Linux":
        try:  # pragma: no cover
            subprocess.run(["apt-get", "-qq", "update"], capture_output=True)
            subprocess.run(["apt-get", "-qq", "install", "-y", "fonts-noto-cjk"], check=True, capture_output=True)
            fm._load_fontmanager(try_read_cache=False)
            name = find()
        except Exception as e:  # pragma: no cover
            if verbose:
                print("could not install a CJK font:", e)
    if name:
        matplotlib.rcParams["font.family"] = [name, "DejaVu Sans"]
        _FONT_STATE["name"] = name
    elif verbose:
        print("WARNING: no Japanese font found; Japanese labels will render as boxes")
    return name


def japanese_font_path():
    """Path of a font file that can draw Japanese (for PIL ImageFont). Calls ensure_japanese_font() if needed; None if unavailable."""
    from matplotlib import font_manager as fm
    if _FONT_STATE["path"] is None:
        name = ensure_japanese_font(verbose=False)
        if name is None:
            return None
        try:
            _FONT_STATE["path"] = fm.findfont(fm.FontProperties(family=name), fallback_to_default=False)
        except Exception:
            return None
    return _FONT_STATE["path"]


def distance_colors(n, near="#2f3e4e", far="#d5dde6"):
    from matplotlib.colors import to_rgb
    a, b = np.array(to_rgb(near)), np.array(to_rgb(far))
    return [tuple(a + (b - a) * (i / max(n - 1, 1)) ** 0.8) for i in range(n)]


def fmt_label(p, show_name=True, show_elev=True, show_dist=True):
    lines = []
    if show_name:
        lines.append(p.get("name_ja", ""))
    sub = []
    if show_elev and p.get("elevation_m") is not None:
        sub.append(f"{p['elevation_m']:,.0f} m")
    if show_dist:
        sub.append(f"{p['distance_m'] / 1000:.1f} km")
    if sub:
        lines.append(" · ".join(sub))
    return "\n".join(lines)


def _wrap(az, center):
    return ((np.asarray(az) - center + 180.0) % 360.0) - 180.0


def place_labels(ax, fig, peaks, texts_kw, max_levels=8, level_px=34, pad_px=4):
    """Greedy placement. ``peaks`` already sorted by priority with x,y data coords. Returns placed list."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    placed_boxes, placed = [], []
    for p in peaks:
        x, y = p["_x"], p["_y"]
        x_px, y_px = ax.transData.transform((x, y))
        ok = False
        for lev in range(max_levels):
            dy = 14 + lev * level_px
            tx, ty = ax.transData.inverted().transform((x_px, y_px + dy))
            t = ax.text(tx, ty, p["_text"], ha="center", va="bottom", **texts_kw)
            bb = t.get_window_extent(r).expanded(1.0, 1.0)
            bb = type(bb)(((bb.x0 - pad_px, bb.y0 - pad_px), (bb.x1 + pad_px, bb.y1 + pad_px)))
            inside = bb.x0 >= ax.bbox.x0 and bb.x1 <= ax.bbox.x1 and bb.y1 <= ax.bbox.y1
            if inside and not any(bb.overlaps(o) for o in placed_boxes):
                placed_boxes.append(bb)
                ax.plot([x, x], [y, ty], lw=0.5, color=texts_kw.get("color", "#222"), alpha=0.6, zorder=3)
                placed.append({**{k: v for k, v in p.items() if not k.startswith("_")}, "label_level": lev})
                ok = True
                break
            t.remove()
        if not ok:
            p["_dropped"] = True
    return placed


def render_panorama(res, peaks, *, center_az=0.0, fov_deg=360.0, show_names=True, show_elev=True, show_dist=True,
                    show_occluded=False, max_labels=40, min_label_elev_deg=None, title=None, figsize=(16, 6.5),
                    dpi=150, ymax_pad_deg=None, equal_angle=False, background="#fbfaf7", ink="#1d2730",
                    bands_edges_m=None):
    """peaks: dicts with name_ja, elevation_m, distance_m, azimuth_deg, elevation_deg(summit angle), status.

    Returns (fig, placed_labels).
    """
    import matplotlib.pyplot as plt

    az = res.azimuth_deg
    half = fov_deg / 2.0
    rel = _wrap(az, center_az)
    order = np.argsort(rel)
    x = rel[order]
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor(background)
    ax.set_facecolor(background)

    sky = res.max_elev_deg[order]
    ymin = np.nanmin(sky) - 0.6
    layers = res.band_max_elev_deg
    if layers is not None:
        n_l = layers.shape[0]
        cols = distance_colors(n_l)
        for k in range(n_l - 1, -1, -1):          # far -> near; nearer = higher zorder
            yk = np.where(np.isnan(layers[k][order]), -90, layers[k][order])
            ax.fill_between(x, ymin - 5, yk, color=cols[k], lw=0, zorder=1 + (n_l - k) * 0.01)
            ax.plot(x, np.where(yk <= -89, np.nan, yk), color=ink, lw=0.35 if k else 0.7, alpha=0.55 if k else 0.9,
                    zorder=1.5 + (n_l - k) * 0.01)
    else:
        ax.fill_between(x, ymin - 5, np.nan_to_num(sky, nan=-90), color="#9fb0c0", lw=0)
        ax.plot(x, sky, color=ink, lw=0.8)

    # summit markers/labels -----------------------------------------------------------------
    vis = [p for p in peaks if p.get("status") == "visible"]
    occ = [p for p in peaks if p.get("status") == "occluded"] if show_occluded else []
    inwin = lambda p: abs(_wrap(p["azimuth_deg"], center_az)) <= half
    vis = [p for p in vis if inwin(p)]
    occ = [p for p in occ if inwin(p)]
    for p in vis:
        p["_x"], p["_y"] = float(_wrap(p["azimuth_deg"], center_az)), float(p["elevation_deg"])
        p["_text"] = fmt_label(p, show_names, show_elev, show_dist)
    # priority: higher summit elevation angle first, then nearer
    vis.sort(key=lambda p: (-p["elevation_deg"], p["distance_m"]))
    if min_label_elev_deg is not None:
        vis = [p for p in vis if p["elevation_deg"] >= min_label_elev_deg]
    vis = vis[: max_labels * 3]
    ytop = max([p["elevation_deg"] for p in vis] + [np.nanmax(sky)]) if vis else np.nanmax(sky)
    pad = ymax_pad_deg if ymax_pad_deg is not None else max(2.5, 0.35 * (ytop - ymin))
    ax.set_xlim(-half, half)
    ax.set_ylim(ymin, ytop + pad)
    if equal_angle:
        ax.set_aspect("equal", adjustable="box")
    for p in occ:
        px, py = float(_wrap(p["azimuth_deg"], center_az)), float(p["elevation_deg"])
        ax.plot([px], [py], marker="x", ms=4, color="#8a8f94", alpha=0.7, zorder=3)
        ax.annotate(p["name_ja"], (px, py), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=6,
                    color="#8a8f94", alpha=0.8, rotation=90)
    ax.plot([p["_x"] for p in vis], [p["_y"] for p in vis], "o", ms=2.6, color=ink, zorder=4)
    placed = place_labels(ax, fig, vis, dict(fontsize=8.5, color=ink, linespacing=1.15, zorder=5))
    placed = placed[:max_labels]

    # axes: compass ticks only ------------------------------------------------------------------
    comp = {0: "N", 45: "NE", 90: "E", 135: "SE", 180: "S", 225: "SW", 270: "W", 315: "NW"}
    ticks, labs = [], []
    for a, n in comp.items():
        r_ = float(_wrap(a, center_az))
        if abs(r_) <= half:
            ticks.append(r_); labs.append(f"{n} {a}°")
    step = 10 if fov_deg <= 90 else 30
    for a in range(0, 360, step):
        r_ = float(_wrap(a, center_az))
        if abs(r_) <= half and a not in comp:
            ticks.append(r_); labs.append(f"{a}°")
    ax.set_xticks(ticks); ax.set_xticklabels(labs, fontsize=7.5, color="#55606a")
    ax.set_yticks([]); ax.tick_params(length=2, color="#aab3bb")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#aab3bb")
    ax.grid(False)
    if title:
        ax.set_title(title, loc="left", fontsize=10, color="#55606a", pad=10)
    fig.text(0.995, 0.01, "標高: 国土地理院 DEM を加工して作成 / 山岳: 国土地理院 日本の主な山岳標高", ha="right", va="bottom",
             fontsize=6, color="#8a949c")
    return fig, placed


def render_panorama_plotly(res, peaks, *, center_az=0.0, fov_deg=360.0, max_labels=40, title=None, background="#fbfaf7"):
    """Interactive (zoom / pan / hover) version; labels are hover text plus text for the highest peaks."""
    import plotly.graph_objects as go

    rel = _wrap(res.azimuth_deg, center_az)
    order = np.argsort(rel)
    x = rel[order]
    fig = go.Figure()
    layers = res.band_max_elev_deg
    ymin = float(np.nanmin(res.max_elev_deg)) - 0.6
    if layers is not None:
        cols = distance_colors(layers.shape[0])
        for k in range(layers.shape[0] - 1, -1, -1):          # far -> near
            yk = np.where(np.isnan(layers[k][order]), ymin - 5, layers[k][order])
            c = "rgb(%d,%d,%d)" % tuple(int(255 * v) for v in cols[k])
            e0, e1 = res.band_edges_m[k]
            fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[yk, np.full_like(yk, ymin - 5)], fill="toself", fillcolor=c,
                                     mode="lines", line=dict(width=0.6, color="rgba(29,39,48,.55)"),
                                     name=f"{e0/1000:g}-{e1/1000:g} km", hoverinfo="skip"))
    else:
        fig.add_trace(go.Scattergl(x=x, y=res.max_elev_deg[order], mode="lines", name="skyline"))
    vis = [p for p in peaks if p.get("status") == "visible"]
    vis.sort(key=lambda p: -p["elevation_deg"])
    fig.add_trace(go.Scatter(
        x=[float(_wrap(p["azimuth_deg"], center_az)) for p in vis], y=[p["elevation_deg"] for p in vis], mode="markers+text",
        text=[p["name_ja"] if i < max_labels else "" for i, p in enumerate(vis)], textposition="top center", textfont=dict(size=11),
        marker=dict(size=5, color="#1d2730"), name="visible peaks",
        hovertext=[f"{p['name_ja']}<br>{p['elevation_m']:,.0f} m · {p['distance_m']/1000:.1f} km<br>az {p['azimuth_deg']:.1f}° el {p['elevation_deg']:.2f}°" for p in vis],
        hoverinfo="text"))
    fig.update_layout(title=title, plot_bgcolor=background, paper_bgcolor=background, height=520, showlegend=False,
                      xaxis=dict(range=[-fov_deg / 2, fov_deg / 2], title=f"azimuth offset from {center_az:.0f}° [deg]", zeroline=False),
                      yaxis=dict(title="elevation [deg]", zeroline=False), margin=dict(l=40, r=20, t=50, b=40))
    return fig
