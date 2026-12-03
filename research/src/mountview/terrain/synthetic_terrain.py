"""Analytic synthetic terrain for sampling studies (no network): narrow Gaussian summits on a flat base.

``FunctionStore`` behaves like a TileStore whose tiles are generated from a height function:
  reduce="point" : each tile pixel = the function at the pixel centre (a decimated pyramid; narrow peaks can vanish)
  reduce="max"   : each tile pixel = the maximum over a supersampled grid inside the pixel (max-preserving pyramid)
These are MODEL choices for a study; real GSI tile generation at coarse zoom levels is not documented here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..dem.tiles import TILE_SIZE, TileStore, pixel_to_lonlat, tile_to_lonlat
from ..geodesy.coords import geodesic_direct

M_PER_DEG_LAT = 111_132.0


@dataclass(frozen=True)
class Summit:
    lat: float
    lon: float
    height_m: float      # height of the summit above the flat base
    sigma_m: float       # Gaussian 1/e half-width: h = H exp(-(d/sigma)^2)
    name: str = ""


def summit_at(obs_lat, obs_lon, az_deg, dist_m, height_m, sigma_m, name=""):
    lat, lon = geodesic_direct(obs_lat, obs_lon, az_deg, dist_m)
    return Summit(float(lat), float(lon), height_m, sigma_m, name)


def gaussian_summits(summits, base_m=0.0):
    """Height function f(lat, lon) -> m. Distances use a local flat approximation around each summit (sub-km scale)."""
    S = list(summits)

    def f(lat, lon):
        lat = np.asarray(lat, dtype=float); lon = np.asarray(lon, dtype=float)
        h = np.full(lat.shape, float(base_m))
        for s in S:
            dn = (lat - s.lat) * M_PER_DEG_LAT
            de = (lon - s.lon) * M_PER_DEG_LAT * np.cos(np.radians(s.lat))
            d2 = dn * dn + de * de
            h = np.maximum(h, base_m + s.height_m * np.exp(-d2 / s.sigma_m ** 2))
        return h
    return f


class FunctionStore(TileStore):
    """TileStore generated from Gaussian summits (tiles are built lazily, only near summits; elsewhere the base height)."""

    def __init__(self, summits, base_m=0.0, reduce="point", tmp="/tmp/mv_func_store", dataset_offsets=None):
        super().__init__(cache_dir=tmp, offline=True)
        self.summits = list(summits)
        self.base_m = float(base_m)
        self.reduce = reduce
        self.dataset_offsets = dataset_offsets or {}
        self.n_tiles_built = 0

    def height_fn(self):
        return gaussian_summits(self.summits, self.base_m)

    def _summits_near_tile(self, z, x, y):
        lon0, lat0 = tile_to_lonlat(x, y, z); lon1, lat1 = tile_to_lonlat(x + 1, y + 1, z)
        out = []
        for s in self.summits:
            m = 5 * s.sigma_m
            dlat, dlon = m / M_PER_DEG_LAT, m / (M_PER_DEG_LAT * np.cos(np.radians(s.lat)))
            if (min(lon0, lon1) - dlon <= s.lon <= max(lon0, lon1) + dlon) and (min(lat0, lat1) - dlat <= s.lat <= max(lat0, lat1) + dlat):
                out.append(s)
        return out

    def get(self, dataset, z, x, y):
        key = (dataset, z, x, y)
        if key in self._mem:
            return self._mem[key]
        self.n_tiles_built += 1
        off = self.dataset_offsets.get(dataset, 0.0)
        near = self._summits_near_tile(z, x, y)
        if not near:
            h = np.full((TILE_SIZE, TILE_SIZE), self.base_m + off, dtype=np.float32)
            self._mem[key] = h
            return h
        px = x * TILE_SIZE + np.arange(TILE_SIZE) + 0.5
        py = y * TILE_SIZE + np.arange(TILE_SIZE) + 0.5
        pxx, pyy = np.meshgrid(px, py)
        if self.reduce == "point":
            lon, lat = pixel_to_lonlat(pxx, pyy, z)
            h = gaussian_summits(near, self.base_m)(lat, lon)
        elif self.reduce == "max":
            # exact maximum of the Gaussian over each pixel square: H * exp(-(d_min/sigma)^2), d_min = distance from the
            # summit to the pixel square (0 if inside). Mercator is locally conformal, so pixel distances scale uniformly.
            from ..dem.tiles import lonlat_to_pixel
            h = np.full(pxx.shape, self.base_m)
            for s in near:
                sx, sy = lonlat_to_pixel(s.lon, s.lat, z)
                mpp = 40_075_016.686 * np.cos(np.radians(s.lat)) / (TILE_SIZE * 2.0 ** z)
                dx = np.maximum(np.abs(pxx - sx) - 0.5, 0.0); dy = np.maximum(np.abs(pyy - sy) - 0.5, 0.0)
                d2 = (dx * dx + dy * dy) * mpp * mpp
                h = np.maximum(h, self.base_m + s.height_m * np.exp(-d2 / s.sigma_m ** 2))
        else:
            raise ValueError("reduce must be 'point' or 'max'")
        h = (h + off).astype(np.float32)
        self._mem[key] = h
        return h
