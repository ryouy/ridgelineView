"""Geoid height N (ellipsoidal height = orthometric height + N) for Japan.

Uses the GSI GSIGEO2011 grid through PROJ (EPSG:6668+6695 -> EPSG:4979). The
grid file is downloaded by PROJ on first use (network required, then cached).
A coarse regular grid is evaluated once and bilinearly interpolated, since N
varies smoothly (~mm per 100 m).
"""
from __future__ import annotations

import numpy as np
import pyproj
from pyproj import Transformer
from scipy.interpolate import RegularGridInterpolator


def geoid_height_exact(lat, lon):
    """N [m] at points (slow, exact PROJ evaluation). Raises if grid unavailable."""
    pyproj.network.set_network_enabled(True)
    t = Transformer.from_crs("EPSG:6668+6695", "EPSG:4979", always_xy=True)
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    _, _, h = t.transform(lon.ravel(), lat.ravel(), np.zeros(lat.size))
    n = np.asarray(h).reshape(lat.shape)
    if not np.all(np.isfinite(n)):
        raise RuntimeError("GSIGEO2011 geoid grid returned non-finite values (outside Japan or grid missing)")
    return n


class GeoidModel:
    """Interpolated geoid heights over a lat/lon box."""

    def __init__(self, lat_min, lat_max, lon_min, lon_max, step_deg=0.05):
        la = np.arange(lat_min - step_deg, lat_max + 2 * step_deg, step_deg)
        lo = np.arange(lon_min - step_deg, lon_max + 2 * step_deg, step_deg)
        LA, LO = np.meshgrid(la, lo, indexing="ij")
        self._interp = RegularGridInterpolator((la, lo), geoid_height_exact(LA, LO),
                                               bounds_error=False, fill_value=None)

    def __call__(self, lat, lon):
        lat = np.asarray(lat, dtype=np.float64)
        lon = np.asarray(lon, dtype=np.float64)
        pts = np.stack([lat.ravel(), lon.ravel()], axis=-1)
        return self._interp(pts).reshape(lat.shape)

    @classmethod
    def around(cls, lat, lon, radius_m, step_deg=0.05):
        dlat = radius_m / 111_000.0
        dlon = dlat / max(np.cos(np.radians(lat)), 0.2)
        return cls(lat - dlat, lat + dlat, lon - dlon, lon + dlon, step_deg)
