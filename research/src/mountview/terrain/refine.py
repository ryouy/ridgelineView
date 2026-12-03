"""Refinement of a point-sampled panorama against narrow summits (spec experiment 11).

Two additive post-processors (the base ``compute_panorama`` is left untouched):

* ``refine_at_candidates`` - dense local sampling of the fine DEM around known summit candidates (e.g. the peak DB).
  Candidates are checked against the DEM first: only the DEM-derived height is ever used; the nominal DB elevation is
  NEVER injected into the skyline. Candidates whose nominal elevation disagrees with the local DEM maximum are skipped.
* ``refine_adaptive_alongray`` - re-visits the top local maxima of each ray with a fine step and the fine DEM zoom.

Both bin points into the existing azimuth grid with a MAX over the bin (conservative: a spike can occupy its whole bin;
it can never be missed). They report how many samples they added so the cost can be compared.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..dem.tiles import DemSampler
from ..geodesy.coords import geodesic_direct, geodesic_inverse, geodetic_to_enu
from .panorama import PanoramaResult


def _angles(lat, lon, h, lat0, lon0, h0):
    e, n, u = geodetic_to_enu(lat, lon, h, lat0, lon0, h0)
    return np.degrees(np.arctan2(u, np.hypot(e, n)))


def _scatter_max(res: PanoramaResult, az_pts, el_pts, d_pts, h_pts):
    step = float(res.azimuth_deg[1] - res.azimuth_deg[0])
    idx = np.rint(np.asarray(az_pts) / step).astype(int) % res.n_azimuth
    best = res.max_elev_deg.copy()
    best[np.isnan(best)] = -np.inf
    new = best.copy()
    # maximum per bin
    mx = np.full(res.n_azimuth, -np.inf)
    np.maximum.at(mx, idx, el_pts)
    upd = mx > best
    new[upd] = mx[upd]
    dist, height = res.dist_at_max_m.copy(), res.height_at_max_m.copy()
    # distance/height of the winning point per updated bin
    win = (np.asarray(el_pts) == mx[idx]) & upd[idx]
    dist[idx[win]] = np.asarray(d_pts)[win]; height[idx[win]] = np.asarray(h_pts)[win]
    new[np.isneginf(new)] = np.nan
    return replace(res, max_elev_deg=new, dist_at_max_m=dist, height_at_max_m=height), int(upd.sum())


def refine_at_candidates(res: PanoramaResult, sampler: DemSampler, lat0, lon0, candidates, *, radius_m=200.0, step_m=4.0, z=14,
                         nominal_tol_m=None):
    """candidates: iterable of dicts with latitude, longitude and (optional) elevation_m.
    The refinement only ever uses DEM heights (never the nominal DB elevation), so a wrong DB elevation cannot create a
    false spike. ``nominal_tol_m=None`` refines every candidate. With a tolerance, candidates whose nominal elevation
    differs from the DEM maximum in the patch by more than the tolerance are *skipped* (strict gate; note this also skips
    genuine summits that the DEM cannot resolve). Either way ``info['candidates']`` lists per candidate the DEM maximum,
    the nominal elevation, their difference and ``potential_underestimate_deg`` = (nominal - DEM max)/distance, an
    upper-bound hint of what the DEM itself cannot show (NOT applied to the skyline). Returns (res, info)."""
    h0 = res.observer_height_m
    az_all, el_all, d_all, h_all, info = [], [], [], [], dict(n_candidates=0, accepted=0, skipped_inconsistent=0, samples=0, bins_changed=0, candidates=[])
    for c in candidates:
        info["n_candidates"] += 1
        dm = np.arange(-radius_m, radius_m + 1e-9, step_m)
        de, dn = np.meshgrid(dm, dm)
        lat = c["latitude"] + dn / 111_132.0
        lon = c["longitude"] + de / (111_132.0 * np.cos(np.radians(c["latitude"])))
        h = sampler.sample(lon, lat, z)
        ok = ~np.isnan(h)
        if not ok.any():
            continue
        info["samples"] += int(ok.sum())
        dem_max = float(np.nanmax(h))
        nom = c.get("elevation_m")
        _, dist_c = geodesic_inverse(lat0, lon0, c["latitude"], c["longitude"])
        diff = None if nom is None else float(nom - dem_max)
        info["candidates"].append(dict(dem_max_m=dem_max, nominal_m=nom, diff_m=diff, distance_m=float(dist_c),
                                       potential_underestimate_deg=None if diff is None else float(np.degrees(max(diff, 0.0) / max(dist_c, 1.0)))))
        if nominal_tol_m is not None and nom is not None and abs(dem_max - nom) > nominal_tol_m:
            info["skipped_inconsistent"] += 1
            continue
        info["accepted"] += 1
        lat_, lon_, h_ = lat[ok], lon[ok], h[ok]
        el = _angles(lat_, lon_, h_, lat0, lon0, h0)
        az, d = geodesic_inverse(lat0, lon0, lat_, lon_)
        az_all.append(az % 360.0); el_all.append(el); d_all.append(d); h_all.append(h_)
    if not az_all:
        return res, info
    out, changed = _scatter_max(res, np.concatenate(az_all), np.concatenate(el_all), np.concatenate(d_all), np.concatenate(h_all))
    info["bins_changed"] = changed
    return out, info


def refine_adaptive_alongray(res: PanoramaResult, sampler: DemSampler, params, *, top_k=3, half_window_m=None, fine_step_m=5.0, z=14, min_dist_m=1000.0):
    """For every azimuth, find the top-k local maxima of the elevation angle along the ray (by re-sampling at the band
    steps) and re-sample +-window around each with the fine DEM. Cost ~ n_az * bands * (k * window/fine_step) samples."""
    h0 = res.observer_height_m
    az = res.azimuth_deg
    best_el = res.max_elev_deg.copy(); best_el[np.isnan(best_el)] = -np.inf
    best_d, best_h = res.dist_at_max_m.copy(), res.height_at_max_m.copy()
    n_samples, changed = 0, np.zeros(az.size, dtype=bool)
    for (d0, d1, step, zoom) in params.bands:
        if d0 >= params.max_distance_m:
            break
        d1 = min(d1, params.max_distance_m)
        if d1 <= min_dist_m:
            continue
        dist = np.arange(max(d0, step, min_dist_m), d1 + 1e-9, step)
        if dist.size < 3:
            continue
        win = half_window_m if half_window_m is not None else step
        sub = np.arange(-win, win + 1e-9, fine_step_m)
        chunk = max(1, int(1_500_000 // (dist.size)))
        for a0 in range(0, az.size, chunk):
            a = az[a0:a0 + chunk][:, None]
            lat, lon = geodesic_direct(params.lat, params.lon, a, dist[None, :])
            h = sampler.sample(lon, lat, int(np.clip(zoom + params.zoom_offset, 1, 15)))
            el = np.where(np.isnan(h), -np.inf, _angles(lat, lon, np.where(np.isnan(h), 0.0, h), params.lat, params.lon, h0))
            k = min(top_k, el.shape[1])
            top = np.argpartition(-el, k - 1, axis=1)[:, :k]                       # (n, k) indices of the highest samples
            dc = dist[top]                                                         # (n, k) distances
            dd = (dc[:, :, None] + sub[None, None, :]).reshape(top.shape[0], -1)   # (n, k*m)
            dd = np.clip(dd, 1.0, None)
            aa = np.broadcast_to(a, dd.shape)
            lat2, lon2 = geodesic_direct(params.lat, params.lon, aa, dd)
            h2 = sampler.sample(lon2, lat2, z)
            ok = ~np.isnan(h2)
            n_samples += int(ok.sum())
            el2 = np.where(ok, _angles(lat2, lon2, np.where(ok, h2, 0.0), params.lat, params.lon, h0), -np.inf)
            j = np.argmax(el2, axis=1); rows = np.arange(el2.shape[0]); cand = el2[rows, j]
            sl = slice(a0, a0 + el2.shape[0])
            better = cand > best_el[sl]
            best_el[sl] = np.where(better, cand, best_el[sl])
            best_d[sl] = np.where(better, dd[rows, j], best_d[sl]); best_h[sl] = np.where(better, h2[rows, j], best_h[sl])
            changed[sl] |= better
    best_el[np.isneginf(best_el)] = np.nan
    return replace(res, max_elev_deg=best_el, dist_at_max_m=best_d, height_at_max_m=best_h), dict(samples=n_samples, bins_changed=int(changed.sum()))


def inject_nominal_elevation(res: PanoramaResult, lat0, lon0, candidates):
    """NEGATIVE CONTROL for the study only -- do NOT use in the product: writes the DB *nominal* elevation at the DB
    coordinates straight into the skyline. A wrong nominal value or position then creates false spikes."""
    h0 = res.observer_height_m
    az_l, el_l, d_l, h_l = [], [], [], []
    for c in candidates:
        if c.get("elevation_m") is None:
            continue
        az, d = geodesic_inverse(lat0, lon0, c["latitude"], c["longitude"])
        az_l.append(az % 360.0); d_l.append(d); h_l.append(c["elevation_m"])
        el_l.append(float(_angles(c["latitude"], c["longitude"], c["elevation_m"], lat0, lon0, h0)))
    if not az_l:
        return res
    out, _ = _scatter_max(res, np.array(az_l), np.array(el_l), np.array(d_l), np.array(h_l))
    return out
