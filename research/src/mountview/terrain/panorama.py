"""360-degree skyline (maximum elevation angle per azimuth) from DEM tiles.

Method (spec 7.6): for each azimuth, march along the ellipsoidal geodesic from
the observer, sample the DEM, convert each terrain point to the observer's ENU
frame via ECEF, and take the maximum elevation angle
    el = atan2(Up, sqrt(E^2 + N^2)).

Sampling follows distance bands (LOD, spec 5.4). NOTE: plain point sampling of
a coarse DEM can miss narrow summits; max-preserving pyramids are future work.

Curvature modes
    "ecef" : exact ellipsoid via ECEF->ENU (curvature included implicitly)
    "none" : flat-earth: Up = h - h0, horizontal = geodesic distance
Refraction (only with "ecef"): effective-radius approximation, the terrain
point is raised by  k * s^2 / (2R)  (k ~ 0.13 standard; 0 = none). Curvature is
never applied twice.

Angles: azimuth clockwise from true north [0,360); elevation up-positive deg.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np

from ..dem.tiles import DemSampler, TileStore
from ..geodesy.coords import (MEAN_EARTH_RADIUS, geodesic_direct,
                              geodetic_to_enu)

# (start_m, end_m, step_m, zoom)  -- provisional values from spec 5.4
LOD_BANDS_DEFAULT = (
    (0.0, 2_000.0, 10.0, 14),
    (2_000.0, 10_000.0, 25.0, 13),
    (10_000.0, 30_000.0, 50.0, 12),
    (30_000.0, 80_000.0, 100.0, 11),
    (80_000.0, 150_000.0, 250.0, 10),
    (150_000.0, 300_000.0, 500.0, 9),
)


@dataclass
class PanoramaParams:
    lat: float
    lon: float
    camera_height_m: float = 1.5      # above ground
    observer_ground_m: float | None = None  # None -> sample DEM
    max_distance_m: float = 50_000.0
    az_step_deg: float = 0.1
    bands: tuple = LOD_BANDS_DEFAULT
    zoom_offset: int = 0              # <0 coarser (step scaled by 2^-offset)
    curvature: str = "ecef"           # "ecef" | "none"
    refraction_k: float = 0.0
    use_5m_near: bool = False         # try dem5a (z15) in the first band
    apply_geoid: bool = False         # add GSIGEO2011 geoid height N to DEM heights (needs network once)

    def to_dict(self):
        d = asdict(self)
        d["bands"] = [list(b) for b in self.bands]
        return d


@dataclass
class PanoramaResult:
    azimuth_deg: np.ndarray          # (N,)
    max_elev_deg: np.ndarray         # (N,) NaN where no valid terrain
    dist_at_max_m: np.ndarray        # (N,)
    height_at_max_m: np.ndarray      # (N,)
    missing_fraction: np.ndarray     # (N,) share of samples with no DEM data
    observer_ground_m: float
    observer_height_m: float
    params: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)
    # optional: per distance-band maximum elevation angle, shape (n_bands, N), NaN = no data in that band.
    band_max_elev_deg: np.ndarray | None = None
    band_edges_m: tuple | None = None   # (start, end) of each band actually computed

    @property
    def n_azimuth(self):
        return self.azimuth_deg.size


def compute_panorama(params: PanoramaParams, store: TileStore | None = None,
                     progress=None) -> PanoramaResult:
    if params.curvature not in ("ecef", "none"):
        raise ValueError("curvature must be 'ecef' or 'none'")
    store = store or TileStore()
    sampler = DemSampler(store)
    t0 = time.perf_counter()

    az = np.arange(0.0, 360.0, params.az_step_deg)
    n_az = az.size

    ground = params.observer_ground_m
    if ground is None:
        # sample the ground from the SAME DEM that the first band uses (z15 -> dem5a); otherwise a 5 m DEM that
        # differs from the 10 m DEM at the observer (seen: +9 m at Aizuwakamatsu castle) buries the eye in the terrain
        first_z = (params.bands[0][3] + params.zoom_offset) if params.bands else 14
        gz = 15 if (params.use_5m_near or first_z >= 15) else 14
        g = sampler.sample(np.array([params.lon]), np.array([params.lat]), gz)[0]
        if np.isnan(g):
            raise ValueError("no DEM data at the observer position; pass observer_ground_m")
        ground = float(g)
    h0 = ground + params.camera_height_m
    geoid = None
    if params.apply_geoid:
        from ..geodesy.geoid import GeoidModel
        geoid = GeoidModel.around(params.lat, params.lon, params.max_distance_m * 1.05)
        h0 = h0 + float(geoid(np.array([params.lat]), np.array([params.lon]))[0])

    best_el = np.full(n_az, -np.inf)
    best_d = np.full(n_az, np.nan)
    best_h = np.full(n_az, np.nan)
    n_missing = np.zeros(n_az)
    band_best = np.full((len(params.bands), n_az), -np.inf)
    band_used = []
    n_total = np.zeros(n_az)

    for bi, (d0, d1, step, zoom) in enumerate(params.bands):
        if d0 >= params.max_distance_m:
            break
        d1 = min(d1, params.max_distance_m)
        scale = 2.0 ** (-params.zoom_offset)
        z = int(np.clip(zoom + params.zoom_offset, 1, 15))
        if bi == 0 and params.use_5m_near:
            z = 15
        dist = np.arange(max(d0, step * scale), d1 + 1e-9, step * scale)
        if dist.size == 0:
            continue
        # chunk azimuths to bound memory (~2M points per chunk)
        chunk = max(1, int(2_000_000 // dist.size))
        for a0 in range(0, n_az, chunk):
            a = az[a0:a0 + chunk][:, None]
            lat, lon = geodesic_direct(params.lat, params.lon, a, dist[None, :])
            h = sampler.sample(lon, lat, z).astype(np.float64)
            valid = ~np.isnan(h)
            h_out = h  # reported heights stay orthometric
            if geoid is not None:
                h = h + geoid(lat, lon)
            if params.curvature == "ecef":
                e, n, u = geodetic_to_enu(lat, lon, np.where(valid, h, 0.0),
                                          params.lat, params.lon, h0)
                if params.refraction_k:
                    u = u + params.refraction_k * dist[None, :] ** 2 / (2.0 * MEAN_EARTH_RADIUS)
                el = np.degrees(np.arctan2(u, np.hypot(e, n)))
            else:
                el = np.degrees(np.arctan2(h - h0, np.broadcast_to(dist[None, :], h.shape)))
            el = np.where(valid, el, -np.inf)
            idx = np.argmax(el, axis=1)
            rows = np.arange(el.shape[0])
            cand = el[rows, idx]
            sl = slice(a0, a0 + el.shape[0])
            band_best[bi, sl] = cand
            better = cand > best_el[sl]
            best_el[sl] = np.where(better, cand, best_el[sl])
            best_d[sl] = np.where(better, dist[idx], best_d[sl])
            best_h[sl] = np.where(better, h_out[rows, idx], best_h[sl])
            n_missing[sl] += (~valid).sum(axis=1)
            n_total[sl] += valid.shape[1]
        band_used.append((float(d0), float(d1)))
        if progress:
            progress(bi + 1, len(params.bands), d1)

    no_data = ~np.isfinite(best_el)
    best_el[no_data] = np.nan
    stats = {
        "seconds_total": round(time.perf_counter() - t0, 3),
        "n_azimuth": int(n_az),
        "azimuths_without_data": int(no_data.sum()),
        "mean_missing_fraction": float(np.mean(n_missing / np.maximum(n_total, 1))),
        "fetch": store.stats.as_dict(),
    }
    return PanoramaResult(
        azimuth_deg=az, max_elev_deg=best_el, dist_at_max_m=best_d,
        height_at_max_m=best_h,
        missing_fraction=n_missing / np.maximum(n_total, 1),
        observer_ground_m=ground, observer_height_m=h0 - (float(geoid(np.array([params.lat]), np.array([params.lon]))[0]) if geoid is not None else 0.0),
        params=params.to_dict(), stats=stats,
        band_max_elev_deg=np.where(np.isfinite(band_best[:len(band_used)]), band_best[:len(band_used)], np.nan),
        band_edges_m=tuple(band_used),
    )
