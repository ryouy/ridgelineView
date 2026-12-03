"""Data-quality checks for the peak table (spec 6.3). Checks only *flag*; source values are never edited."""
from __future__ import annotations

import numpy as np

from ..geodesy import geodesic_inverse

PEAK_FIELDS = ["id", "name_ja", "name_kana", "name_en", "aliases", "latitude", "longitude", "elevation_m",
               "mountain_range", "mountain_area", "prefectures", "country_code", "source", "source_id",
               "updated_at", "confidence"]

JAPAN_BOX = (20.0, 46.5, 122.0, 154.5)   # lat_min, lat_max, lon_min, lon_max (incl. remote islands)


def check_validity(rows):
    """Range / completeness checks -> {id: [flags]}."""
    out = {}
    for r in rows:
        f = []
        la, lo, el = r["latitude"], r["longitude"], r["elevation_m"]
        if la is None or lo is None:
            f.append("missing_coordinates")
        elif not (JAPAN_BOX[0] <= la <= JAPAN_BOX[1] and JAPAN_BOX[2] <= lo <= JAPAN_BOX[3]):
            f.append("outside_japan_box")
        if el is None:
            f.append("missing_elevation")
        elif not (0 <= el <= 3800):
            f.append("elevation_out_of_range")
        if not r.get("name_ja"):
            f.append("missing_name")
        if not r.get("name_kana"):
            f.append("missing_kana")
        out[r["id"]] = f
    return out


def _pairwise_km(rows):
    la = np.array([r["latitude"] for r in rows]); lo = np.array([r["longitude"] for r in rows])
    return la, lo


def detect_near_duplicates(rows, max_dist_m=200.0):
    """Pairs of entries closer than max_dist_m (possible duplicates / twin summits). Returns list of dicts."""
    la, lo = _pairwise_km(rows)
    order = np.argsort(la)
    out = []
    for ii, i in enumerate(order):
        for j in order[ii + 1:]:
            if (la[j] - la[i]) * 111_000 > max_dist_m:
                break
            _, d = geodesic_inverse(la[i], lo[i], la[j], lo[j])
            if d <= max_dist_m:
                out.append(dict(a=rows[i]["id"], b=rows[j]["id"], name_a=rows[i]["name_ja"], name_b=rows[j]["name_ja"],
                                distance_m=float(d), same_name=rows[i]["name_ja"] == rows[j]["name_ja"],
                                elev_a=rows[i]["elevation_m"], elev_b=rows[j]["elevation_m"]))
    return out


def detect_homonyms(rows, far_m=5_000.0):
    """Same name_ja (or same group+peak) in different places -> distinct mountains that must not be merged."""
    by = {}
    for r in rows:
        by.setdefault(r["name_ja"], []).append(r)
    out = []
    for name, g in by.items():
        if len(g) < 2:
            continue
        la = np.array([x["latitude"] for x in g]); lo = np.array([x["longitude"] for x in g])
        far = False
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                if geodesic_inverse(la[i], lo[i], la[j], lo[j])[1] > far_m:
                    far = True
        out.append(dict(name_ja=name, count=len(g), ids=[x["id"] for x in g],
                        prefectures=[x["prefectures"] for x in g], distinct_places=far))
    return out


def dem_check(rows, sampler, radius_m=150.0, step_m=15.0, z=14, warn_m=15.0, bad_m=50.0):
    """Compare nominal elevation with the DEM (orthometric; same basis as GSI elevations).

    Reports DEM at the stated coordinate, DEM maximum within radius_m and where it is.
    Does NOT modify the source coordinates: a correction candidate is only reported.
    status: ok | warn | mismatch | no_dem
    """
    n = int(radius_m // step_m)
    off = np.arange(-n, n + 1) * step_m
    E, N = np.meshgrid(off, off)
    inside = np.hypot(E, N) <= radius_m
    out = {}
    for r in rows:
        la, lo = r["latitude"], r["longitude"]
        dlat = N[inside] / 111_320.0
        dlon = E[inside] / (111_320.0 * np.cos(np.radians(la)))
        h = sampler.sample(lo + dlon, la + dlat, z)
        h0 = float(sampler.sample(np.array([lo]), np.array([la]), z)[0])
        if not np.isfinite(h).any() or np.isnan(h0):
            out[r["id"]] = dict(dem_at_point_m=None, dem_max_m=None, status="no_dem", flags=["no_dem_data"])
            continue
        k = int(np.nanargmax(h))
        maxh = float(h[k])
        cand_lat, cand_lon = la + float(dlat[k]), lo + float(dlon[k])
        diff_pt = h0 - r["elevation_m"]
        diff_max = maxh - r["elevation_m"]
        # nominal elevation should be near the DEM max in the neighbourhood (DEM10 error ~ several m)
        worst = min(abs(diff_pt), abs(diff_max))
        status = "ok" if worst <= warn_m else ("warn" if worst <= bad_m else "mismatch")
        flags = []
        if diff_max < -warn_m:
            flags.append("nominal_higher_than_dem")
        if diff_max > warn_m:
            flags.append("dem_higher_nearby")
        out[r["id"]] = dict(dem_at_point_m=round(h0, 1), dem_max_m=round(maxh, 1), diff_point_m=round(diff_pt, 1),
                            diff_max_m=round(diff_max, 1), status=status, flags=flags,
                            candidate_lat=round(cand_lat, 6), candidate_lon=round(cand_lon, 6),
                            candidate_offset_m=round(float(np.hypot(E[inside][k], N[inside][k])), 0))
    return out
