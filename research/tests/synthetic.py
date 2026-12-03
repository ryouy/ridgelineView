"""Synthetic terrain tile store for tests (no network)."""
import numpy as np
from mountview.dem.tiles import TileStore, TILE_SIZE, pixel_to_lonlat
from mountview.geodesy import geodesic_inverse


class SyntheticStore(TileStore):
    def __init__(self, height_fn, nodata_fn=None, tmp="/tmp/mv_synth", dataset_offsets=None):
        super().__init__(cache_dir=tmp, offline=True)
        self.height_fn = height_fn      # f(lat, lon) -> metres
        self.nodata_fn = nodata_fn      # f(lat, lon) -> bool mask
        self.dataset_offsets = dataset_offsets or {}   # e.g. {'dem5a_png': 9.0}: constant offset per dataset

    def get(self, dataset, z, x, y):
        key = (dataset, z, x, y)
        if key in self._mem:
            return self._mem[key]
        px = x * TILE_SIZE + np.arange(TILE_SIZE) + 0.5
        py = y * TILE_SIZE + np.arange(TILE_SIZE) + 0.5
        pxx, pyy = np.meshgrid(px, py)
        lon, lat = pixel_to_lonlat(pxx, pyy, z)
        h = (self.height_fn(lat, lon) + self.dataset_offsets.get(dataset, 0.0)).astype(np.float32)
        if self.nodata_fn is not None:
            h = np.where(self.nodata_fn(lat, lon), np.nan, h).astype(np.float32)
        self._mem[key] = h
        return h


def cone(lat0, lon0, peak_h, radius_m, base_h=0.0):
    def f(lat, lon):
        _, d = geodesic_inverse(lat0, lon0, lat, lon)
        return base_h + np.clip(1 - d / radius_m, 0, None) * (peak_h - base_h)
    return f
