"""End-to-end helper: observer position -> panorama layers -> peak line-of-sight -> labelled result."""
from __future__ import annotations

from pathlib import Path

from .dem import DemSampler, TileStore
from .peaks import PeakDB
from .terrain import PanoramaParams, compute_panorama
from .visibility import line_of_sight, LABEL_JA


def find_peak_db(start=None):
    """Locate data/peaks/peaks_gsi1003.sqlite by walking up from ``start`` (default: this file)."""
    p = Path(start or __file__).resolve()
    for q in [p, *p.parents]:
        c = q / "data" / "peaks" / "peaks_gsi1003.sqlite"
        if c.exists():
            return c
    raise FileNotFoundError("data/peaks/peaks_gsi1003.sqlite not found; run data/scripts/build_peak_db.py")


def labeled_panorama(lat, lon, *, observer_ground_m=None, camera_height_m=1.5, max_distance_m=100_000.0,
                     az_step_deg=0.1, zoom_offset=0, tol_m=10.0, summit_guard_m=200.0, refraction_k=0.0,
                     db_path=None, cache_dir="research/.cache/gsi", store=None, progress=None, keep_profiles=False):
    """Returns (PanoramaResult with band layers, list of peak dicts with visibility fields)."""
    store = store or TileStore(cache_dir=cache_dir)
    res = compute_panorama(PanoramaParams(lat, lon, camera_height_m=camera_height_m, observer_ground_m=observer_ground_m,
                                          max_distance_m=max_distance_m, az_step_deg=az_step_deg,
                                          zoom_offset=zoom_offset, refraction_k=refraction_k), store, progress=progress)
    sampler = DemSampler(store)
    db = PeakDB(db_path or find_peak_db())
    peaks = []
    for p in db.search_radius(lat, lon, max_distance_m):
        r = line_of_sight(sampler, lat, lon, res.observer_height_m, p["latitude"], p["longitude"], p["elevation_m"],
                          tol_m=tol_m, summit_guard_m=summit_guard_m, refraction_k=refraction_k,
                          keep_profile=keep_profiles)
        peaks.append({**p, "status": r.status, "status_ja": LABEL_JA[r.status], "confidence": r.confidence,
                      "distance_m": r.distance_m, "azimuth_deg": r.azimuth_deg, "elevation_deg": r.elevation_deg,
                      "max_excess_m": r.max_excess_m, "occluder": r.occluder, "missing_fraction": r.missing_fraction,
                      "profile": r.profile})
    return res, peaks
