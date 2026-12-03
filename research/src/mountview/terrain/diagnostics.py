"""Diagnostics for terrain-derived skylines (additive; the engine is unchanged)."""
from __future__ import annotations

import numpy as np

from .panorama import PanoramaResult


def near_field_mask(res: PanoramaResult, d_near_m: float = 200.0):
    """Boolean per azimuth: True where the skyline maximum comes from terrain closer than ``d_near_m``.

    A DEM with ~10 m mesh and metre-level vertical error cannot give reliable angles that close: 5 m of height
    uncertainty at 10 m distance is ~27 deg. Such azimuths should be excluded (or down-weighted) when the skyline is
    used for matching against photographs, where nearby trees/buildings dominate anyway. Observers on open ground
    typically have no such azimuth; hillside observers can have hundreds."""
    d = np.asarray(res.dist_at_max_m, dtype=float)
    return np.isfinite(d) & (d < d_near_m)


def near_field_report(res: PanoramaResult, d_near_m: float = 200.0) -> dict:
    m = near_field_mask(res, d_near_m)
    e = np.asarray(res.max_elev_deg, dtype=float)
    return dict(d_near_m=d_near_m, n_azimuth=int(e.size), n_near_dominated=int(m.sum()), fraction=float(m.mean()),
                max_el_near_deg=float(np.nanmax(e[m])) if m.any() else None,
                max_el_all_deg=float(np.nanmax(e)) if np.isfinite(e).any() else None)


def missing_azimuth_ranges(res: PanoramaResult, threshold: float = 0.2):
    """Contiguous azimuth ranges (circular) where DEM data are missing: no skyline value, or more than ``threshold`` of the
    samples along the ray are NaN. Returns a list of dicts(az_from, az_to, mean_missing_fraction); [] if complete."""
    bad = (~np.isfinite(res.max_elev_deg)) | (np.asarray(res.missing_fraction) > threshold)
    if not bad.any():
        return []
    if bad.all():
        return [dict(az_from=0.0, az_to=360.0, mean_missing_fraction=float(np.mean(res.missing_fraction)))]
    step = float(res.azimuth_deg[1] - res.azimuth_deg[0])
    start = int(np.flatnonzero(~bad)[0])                      # rotate so the scan starts on a good bin: segments never wrap
    idx = (np.arange(bad.size) + start) % bad.size
    b = bad[idx]
    d = np.diff(np.concatenate([[0], b.astype(int), [0]]))
    out = []
    for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        sel = idx[s:e]
        out.append(dict(az_from=float(res.azimuth_deg[sel[0]]), az_to=float((res.azimuth_deg[sel[-1]] + step) % 360.0 or 360.0),
                        mean_missing_fraction=float(np.mean(res.missing_fraction[sel]))))
    return out


# ---------------------------------------------------------------- uncertainty-aware near-field weighting
def near_field_weights(dist_m, f_px: float, scale_px: float, sigma_h_m: float = 4.0, min_dist_m: float = 10.0):
    """Per-azimuth weight in (0, 1] for the skyline value, from the geometry-induced angular uncertainty.

    A terrain point at distance d with vertical uncertainty ``sigma_h_m`` (DEM error; ASSUMED, default 4 m) moves its
    elevation angle by sigma_h/d rad, i.e. sigma_px = f_px * sigma_h / d pixels. Compared with the matching tolerance
    ``scale_px`` this gives  w = 1 / (1 + (sigma_px / scale_px)^2)  (inverse-variance style).
    Nothing is hard-excluded: a real hill 1 km away keeps a moderate weight, terrain within tens of metres is ignored.
    Returns an array like ``dist_m`` (NaN distances -> weight 1: no information, no penalty)."""
    d = np.asarray(dist_m, dtype=float)
    sig = f_px * sigma_h_m / np.maximum(d, min_dist_m)
    w = 1.0 / (1.0 + (sig / scale_px) ** 2)
    return np.where(np.isfinite(d), w, 1.0)


def near_field_segments(res: PanoramaResult, f_px: float, scale_px: float, sigma_h_m: float = 4.0, weight_below: float = 0.5, peaks=None, peak_range_m: float = 3000.0):
    """Contiguous azimuth ranges whose weight is below ``weight_below``, with the reason, the distances involved and any
    database peaks closer than ``peak_range_m`` whose azimuth falls inside (so a REAL nearby mountain that is being
    down-weighted is visible to the user instead of silently ignored)."""
    w = near_field_weights(res.dist_at_max_m, f_px, scale_px, sigma_h_m)
    low = w < weight_below
    if not low.any():
        return []
    step = float(res.azimuth_deg[1] - res.azimuth_deg[0])
    idx0 = int(np.flatnonzero(~low)[0]) if (~low).any() else 0
    order = (np.arange(low.size) + idx0) % low.size
    b = low[order]
    d = np.diff(np.concatenate([[0], b.astype(int), [0]]))
    out = []
    for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        sel = order[s:e]
        a0, a1 = float(res.azimuth_deg[sel[0]]), float((res.azimuth_deg[sel[-1]] + step) % 360.0 or 360.0)
        dm = res.dist_at_max_m[sel]
        sig_px = f_px * sigma_h_m / max(float(np.nanmedian(dm)), 10.0)
        inside = []
        for p in (peaks or []):
            if p.get("distance_m", 1e18) <= peak_range_m:
                pa = p["azimuth_deg"] % 360.0
                if (a0 <= pa < a1) if a0 <= a1 else (pa >= a0 or pa < a1):
                    inside.append(dict(name=p.get("name_ja"), distance_m=p["distance_m"], elevation_deg=p["elevation_deg"], status=p.get("status")))
        out.append(dict(az_from=a0, az_to=a1, n_bins=int(sel.size), min_distance_m=float(np.nanmin(dm)), median_distance_m=float(np.nanmedian(dm)),
                        min_weight=float(w[sel].min()), mean_weight=float(w[sel].mean()), max_el_deg=float(np.nanmax(res.max_elev_deg[sel])),
                        reason=f"skyline here is set by terrain {np.nanmedian(dm):.0f} m away; assumed DEM vertical uncertainty {sigma_h_m:g} m = +-{sig_px:.0f} px at f={f_px:.0f} px (matching scale {scale_px:.1f} px)",
                        nearby_peaks_inside=inside))
    return out
