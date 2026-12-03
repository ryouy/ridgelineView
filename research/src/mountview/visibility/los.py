"""Per-peak line-of-sight visibility on DEM terrain (spec 7.8).

For one observer and one peak the terrain is sampled ONLY along the geodesic from observer to peak
(samples nearer to the observer than the peak, excluding a summit guard zone). Each terrain sample is
compared with the sight line to the summit in the observer's ENU frame (curvature included via ECEF):

    excess_m(d) = horiz(d) * tan(el_terrain(d) - el_peak)     [m above (+) / below (-) the sight line]

Decision. tol(d) = tol_m * min(1, d / tol_ramp_m) is the vertical DEM tolerance at distance d from the
observer (the observer's own height is defined relative to the DEM, so near the observer the DEM error
is not independent of the eye position; default tol_m = 10 m, ramp 500 m):
    max(excess - tol) > 0                    -> occluded
    max(excess + tol) < 0                    -> visible
    otherwise                                -> undetermined  (grazing: within DEM error of the sight line)
    >max_missing_fraction of samples NaN and not already proven occluded -> data_missing
    (also when the DEM has no data at the observer or the peak)

"visible" here means *terrain-wise* visible (DEM). Trees, buildings and clouds are not modelled.
The confidence value is a heuristic in [0,1] from the clearance margin and data completeness; it is not
a calibrated probability.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..dem.tiles import DemSampler
from ..geodesy import (MEAN_EARTH_RADIUS, enu_to_az_el_range, geodesic_direct,
                       geodesic_inverse, geodetic_to_enu)
from ..benchmark import zoom_for_spacing
from ..terrain.panorama import LOD_BANDS_DEFAULT

VISIBLE, OCCLUDED, UNDETERMINED, NO_DATA = "visible", "occluded", "undetermined", "data_missing"
LABEL_JA = {VISIBLE: "可視", OCCLUDED: "遮蔽", UNDETERMINED: "判定不能", NO_DATA: "データ不足"}


@dataclass
class LosResult:
    status: str
    confidence: float
    distance_m: float
    azimuth_deg: float
    elevation_deg: float                 # elevation angle of the summit
    max_excess_m: float | None           # most positive (terrain above sight line); negative = clearance
    occluder: dict | None                # lat, lon, distance_m, height_m (DEM), excess_m
    missing_fraction: float
    n_samples: int
    profile: dict = field(default_factory=dict)   # for plotting (optional)


def _profile_distances(D, guard_m, bands=LOD_BANDS_DEFAULT):
    """Sample distances (m) from the observer up to D - guard, spacing following the LOD bands."""
    end = D - guard_m
    out = []
    for d0, d1, step, z in bands:
        if d0 >= end:
            break
        out.append((np.arange(max(d0, step), min(d1, end) + 1e-9, step), z))
    # dense sampling near the observer is already covered by the first band; ensure at least a few samples
    if not out:
        out.append((np.linspace(end / 20, end, 20), 14))
    return out


def line_of_sight(sampler: DemSampler, lat0, lon0, h0, peak_lat, peak_lon, peak_elev_m, *,
                  tol_m=10.0, tol_ramp_m=500.0, summit_guard_m=200.0, max_missing_fraction=0.05, refraction_k=0.0,
                  keep_profile=False, bands=LOD_BANDS_DEFAULT) -> LosResult:
    """Visibility of one summit from (lat0, lon0, eye height h0 [orthometric, m])."""
    az, D = geodesic_inverse(lat0, lon0, peak_lat, peak_lon)
    az, D = float(az), float(D)
    e, n, u = geodetic_to_enu(peak_lat, peak_lon, peak_elev_m, lat0, lon0, h0)
    if refraction_k:
        u = u + refraction_k * D**2 / (2 * MEAN_EARTH_RADIUS)
    _, el_peak, _ = enu_to_az_el_range(e, n, u)
    el_peak = float(el_peak)
    if D < 50.0:
        return LosResult(UNDETERMINED, 0.0, D, az, el_peak, None, None, 0.0, 0)

    guard = min(summit_guard_m, 0.5 * D)
    dist, hgt = [], []
    for d, z in _profile_distances(D, guard, bands):
        lat, lon = geodesic_direct(lat0, lon0, az, d)
        hgt.append(sampler.sample(lon, lat, z).astype(np.float64)); dist.append(d)
    dist = np.concatenate(dist); hgt = np.concatenate(hgt)
    lat, lon = geodesic_direct(lat0, lon0, az, dist)
    valid = np.isfinite(hgt)
    miss = float(1.0 - valid.mean())
    if valid.any():
        ee, nn, uu = geodetic_to_enu(lat[valid], lon[valid], hgt[valid], lat0, lon0, h0)
        if refraction_k:
            uu = uu + refraction_k * dist[valid] ** 2 / (2 * MEAN_EARTH_RADIUS)
        horiz = np.hypot(ee, nn)
        el_t = np.degrees(np.arctan2(uu, horiz))
        excess = horiz * np.tan(np.radians(el_t - el_peak))
        tol = tol_m * np.minimum(1.0, dist[valid] / tol_ramp_m)
        k = int(np.argmax(excess - tol))
        max_ex = float(excess.max())
        worst_occ = float((excess - tol).max())     # >0 : terrain surely above the sight line
        worst_vis = float((excess + tol).max())     # <0 : sight line surely above all terrain
        # report the highest-above-sight-line sample at >= 100 m (samples right at the observer only reflect eye height)
        far = dist[valid] >= 100.0
        kk = int(np.flatnonzero(far)[np.argmax(excess[far])]) if far.any() else k
        iv = np.flatnonzero(valid)[kk]
        occluder = dict(lat=float(lat[iv]), lon=float(lon[iv]), distance_m=float(dist[iv]),
                        height_m=float(hgt[iv]), excess_m=float(excess[kk]))
    else:
        max_ex, occluder, worst_occ, worst_vis = None, None, None, None

    comp = 1 - min(miss * 5, 0.5)
    if worst_occ is not None and worst_occ > 0:
        status = OCCLUDED
        conf = min(1.0, worst_occ / (3 * tol_m) + 0.5) * comp
    elif miss > max_missing_fraction or max_ex is None:
        status, conf = NO_DATA, 0.0
    elif worst_vis < 0:
        status = VISIBLE
        conf = min(1.0, -worst_vis / (3 * tol_m) + 0.5) * comp
    else:
        status, conf = UNDETERMINED, 0.25
    if status in (VISIBLE, NO_DATA):
        occluder = None          # only occluded / grazing cases have a meaningful blocking location
    prof = {}
    if keep_profile and valid.any():
        prof = dict(dist=dist, height=hgt, lat=lat, lon=lon, horiz_valid=horiz, el_valid=el_t, valid=valid,
                    sight_el_deg=el_peak)
    return LosResult(status, float(conf), D, az, el_peak, max_ex, occluder, miss, int(dist.size), prof)


def peaks_in_range(peaks, lat0, lon0, max_distance_m):
    """Geometry-only pre-filter: peaks within range with azimuth/distance (no terrain)."""
    out = []
    for p in peaks:
        az, d = geodesic_inverse(lat0, lon0, p["latitude"], p["longitude"])
        if d <= max_distance_m:
            out.append({**p, "distance_m": float(d), "azimuth_deg": float(az)})
    return sorted(out, key=lambda x: x["distance_m"])
