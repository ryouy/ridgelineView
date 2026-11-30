"""Stitch GSI tiles covering a lon/lat box into one array."""
from __future__ import annotations

import numpy as np

from .tiles import TILE_SIZE, TileStore, lonlat_to_tile, pixel_to_lonlat


def mosaic_bbox(store: TileStore, dataset: str, z: int, lon_min, lat_min, lon_max, lat_max):
    """Return dict(elev (H,W) float32 NaN=missing, lon_nw, lat_nw, lon_se, lat_se, tiles, missing_tiles)."""
    x0, y1 = lonlat_to_tile(lon_min, lat_min, z)
    x1, y0 = lonlat_to_tile(lon_max, lat_max, z)
    x0, x1, y0, y1 = int(x0), int(x1), int(y0), int(y1)
    tiles = [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
    store.prefetch(dataset, z, tiles)
    h = np.full(((y1 - y0 + 1) * TILE_SIZE, (x1 - x0 + 1) * TILE_SIZE), np.nan, np.float32)
    missing = []
    for x, y in tiles:
        t = store.get(dataset, z, x, y)
        if t is None:
            missing.append((x, y))
            continue
        h[(y - y0) * TILE_SIZE:(y - y0 + 1) * TILE_SIZE,
          (x - x0) * TILE_SIZE:(x - x0 + 1) * TILE_SIZE] = t
    lon_nw, lat_nw = pixel_to_lonlat(x0 * TILE_SIZE, y0 * TILE_SIZE, z)
    lon_se, lat_se = pixel_to_lonlat((x1 + 1) * TILE_SIZE, (y1 + 1) * TILE_SIZE, z)
    return dict(elev=h, lon_nw=float(lon_nw), lat_nw=float(lat_nw), lon_se=float(lon_se),
                lat_se=float(lat_se), tiles=tiles, missing_tiles=missing, zoom=z, dataset=dataset)
