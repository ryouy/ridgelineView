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
                     db_path=None, cache_dir="research/.cache/gsi", store=None, progress=None, keep_profiles=False,
                     refine_summits=False, robust=False, robust_pos_sigma_m=30.0, robust_elev_sigma_m=5.0):
    """Returns (PanoramaResult with band layers, list of peak dicts with visibility fields).

    refine_summits=True : after the normal computation, dense-resample the fine DEM around the peak-DB candidates
                          (terrain/refine.py, experiment 11). Only DEM heights are used, never the DB elevation.
    robust=True         : classify visibility with perturbation ensembles (visibility/robust.py): grazing cases become
                          'undetermined'. The plain per-peak result is kept as ``status_nominal``."""
    store = store or TileStore(cache_dir=cache_dir)
    res = compute_panorama(PanoramaParams(lat, lon, camera_height_m=camera_height_m, observer_ground_m=observer_ground_m,
                                          max_distance_m=max_distance_m, az_step_deg=az_step_deg,
                                          zoom_offset=zoom_offset, refraction_k=refraction_k), store, progress=progress)
    sampler = DemSampler(store)
    db = PeakDB(db_path or find_peak_db())
    peaks = []
    for p in db.search_radius(lat, lon, max_distance_m):
        kw = dict(tol_m=tol_m, summit_guard_m=summit_guard_m, refraction_k=refraction_k)
        r = line_of_sight(sampler, lat, lon, res.observer_height_m, p["latitude"], p["longitude"], p["elevation_m"],
                          keep_profile=keep_profiles, **kw)
        extra = {}
        if robust:
            from .visibility.robust import line_of_sight_robust
            rr = line_of_sight_robust(sampler, lat, lon, res.observer_height_m, p["latitude"], p["longitude"], p["elevation_m"],
                                      pos_sigma_m=robust_pos_sigma_m, elev_sigma_m=robust_elev_sigma_m, **kw)
            extra = dict(status_nominal=r.status, robust_statuses=rr.statuses)
            r = type(r)(rr.status, rr.confidence if rr.status != r.status else r.confidence, r.distance_m, r.azimuth_deg,
                        r.elevation_deg, r.max_excess_m, r.occluder, r.missing_fraction, r.n_samples, r.profile)
        peaks.append({**p, **extra, "status": r.status, "status_ja": LABEL_JA[r.status], "confidence": r.confidence,
                      "distance_m": r.distance_m, "azimuth_deg": r.azimuth_deg, "elevation_deg": r.elevation_deg,
                      "max_excess_m": r.max_excess_m, "occluder": r.occluder, "missing_fraction": r.missing_fraction,
                      "profile": r.profile})
    if refine_summits and peaks:
        from .terrain.refine import refine_at_candidates
        res, _info = refine_at_candidates(res, sampler, lat, lon, peaks, radius_m=200.0, step_m=4.0, nominal_tol_m=None)
        res.stats["summit_refinement"] = {k: v for k, v in _info.items() if k != "candidates"}
    return res, peaks
