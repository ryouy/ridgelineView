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
