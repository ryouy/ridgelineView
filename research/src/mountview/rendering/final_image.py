"""Final (clean) image export, separate from the debug views.

The debug views draw the detected skyline, several colours and status banners. The final image shows ONLY what the app would:
a thin skyline, discreet summit markers and Japanese labels (name / elevation / distance) over the photograph, plus the data
attribution. It never includes detection lines, residuals or confidence numbers.
"""
from __future__ import annotations

import math

import numpy as np

from ..projection import Camera
from .overlay import render_overlay

ATTRIBUTION = "標高: 国土地理院DEMを加工して作成 / 山岳: 国土地理院 日本の主な山岳標高"


def export_final_image(photo, cam: Camera, az, el, peaks, path, *, dh_m: float = 0.0, dist=None, alpha: float = 0.9, line_px: float | None = 1.3,
                       max_px: int = 2400, show_names=True, show_elev=True, show_dist=True, max_labels: int = 14, banner: str | None = None):
    """Write a PNG; returns the path. ``dh_m`` applies the same first-order observer-height change as the manual aligner."""
    pk = [p for p in peaks if p.get("status") in ("visible", "undetermined")]
    if dh_m:
        el = el - np.degrees(dh_m / np.maximum(dist if dist is not None else 20_000.0, 100.0))
        pk = [dict(p, elevation_deg=p["elevation_deg"] - math.degrees(dh_m / max(p["distance_m"], 100.0))) for p in pk]
    fig = render_overlay(photo, cam, az, el, pk, max_px=max_px, sky_color="#ffffff", sky_alpha=alpha, sky_width_px=line_px, show_names=show_names, show_elev=show_elev,
                         show_dist=show_dist, show_markers=True, max_labels=max_labels, title=banner, attribution=ATTRIBUTION, font_px=max(16, max_px / 75))
    fig.savefig(path, dpi=fig.dpi)
    return path
