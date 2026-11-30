"""Geodetic / ECEF / ENU conversions (WGS84).

Conventions
-----------
* Latitude/longitude in degrees, east-positive longitude.
* ``h`` is a height in metres. GSI DEM values are orthometric heights
  (above the geoid, Tokyo Bay mean sea level). This module treats ``h`` as the
  ellipsoidal height argument as-is; the geoid undulation (~+35..+45 m in Japan)
  is NOT applied. Within one panorama the observer and the terrain share the
  same offset to first order, so the effect on elevation angles is tiny, but it
  is a known approximation (see docs/GEODESY.md).
* ENU: East, North, Up axes with the observer at the origin.
* Azimuth: degrees clockwise from true north, range [0, 360).
* Elevation angle: degrees above the observer's local horizontal plane.
* All computations use float64.
"""
from __future__ import annotations

import numpy as np
from pyproj import Geod

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_B = WGS84_A * (1.0 - WGS84_F)
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
MEAN_EARTH_RADIUS = 6371008.8  # IUGG mean radius R1

_GEOD = Geod(a=WGS84_A, f=WGS84_F)


def wrap_azimuth_deg(az):
    """Wrap azimuth into [0, 360). Works on scalars and arrays."""
    return np.mod(az, 360.0)


def geodetic_to_ecef(lat_deg, lon_deg, h):
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    lon = np.radians(np.asarray(lon_deg, dtype=np.float64))
    h = np.asarray(h, dtype=np.float64)
    sl, cl = np.sin(lat), np.cos(lat)
    n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sl * sl)
    x = (n + h) * cl * np.cos(lon)
    y = (n + h) * cl * np.sin(lon)
    z = (n * (1.0 - WGS84_E2) + h) * sl
    return x, y, z


def ecef_to_geodetic(x, y, z):
    """Closed-form-ish (Bowring, iterated) ECEF -> (lat_deg, lon_deg, h)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1.0 - WGS84_E2))
    for _ in range(6):
        sl = np.sin(lat)
        n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sl * sl)
        h = p / np.cos(lat) - n
        lat = np.arctan2(z, p * (1.0 - WGS84_E2 * n / (n + h)))
    sl = np.sin(lat)
    n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sl * sl)
    h = p / np.cos(lat) - n
    return np.degrees(lat), np.degrees(lon), h


def _enu_rotation(lat0_deg, lon0_deg):
    lat0, lon0 = np.radians(lat0_deg), np.radians(lon0_deg)
    sl, cl, so, co = np.sin(lat0), np.cos(lat0), np.sin(lon0), np.cos(lon0)
    east = np.array([-so, co, 0.0])
    north = np.array([-sl * co, -sl * so, cl])
    up = np.array([cl * co, cl * so, sl])
    return east, north, up


def ecef_to_enu(x, y, z, lat0_deg, lon0_deg, h0):
    """ECEF -> ENU relative to an observer at (lat0, lon0, h0)."""
    x0, y0, z0 = geodetic_to_ecef(lat0_deg, lon0_deg, h0)
    dx, dy, dz = np.asarray(x) - x0, np.asarray(y) - y0, np.asarray(z) - z0
    east, north, up = _enu_rotation(lat0_deg, lon0_deg)
    e = east[0] * dx + east[1] * dy + east[2] * dz
    n = north[0] * dx + north[1] * dy + north[2] * dz
    u = up[0] * dx + up[1] * dy + up[2] * dz
    return e, n, u


def geodetic_to_enu(lat_deg, lon_deg, h, lat0_deg, lon0_deg, h0):
    x, y, z = geodetic_to_ecef(lat_deg, lon_deg, h)
    return ecef_to_enu(x, y, z, lat0_deg, lon0_deg, h0)


def enu_to_az_el_range(e, n, u):
    """ENU -> (azimuth_deg in [0,360), elevation_deg, slant range m)."""
    e, n, u = (np.asarray(v, dtype=np.float64) for v in (e, n, u))
    horiz = np.hypot(e, n)
    az = wrap_azimuth_deg(np.degrees(np.arctan2(e, n)))
    el = np.degrees(np.arctan2(u, horiz))
    return az, el, np.sqrt(horiz**2 + u**2)


def geodesic_inverse(lat1, lon1, lat2, lon2):
    """Ellipsoidal geodesic: (forward azimuth deg [0,360), distance m)."""
    la1, lo1, la2, lo2 = np.broadcast_arrays(
        *(np.asarray(v, dtype=np.float64) for v in (lat1, lon1, lat2, lon2)))
    az12, _az21, dist = _GEOD.inv(lo1.ravel(), la1.ravel(), lo2.ravel(), la2.ravel())
    shape = la1.shape
    return (wrap_azimuth_deg(np.asarray(az12).reshape(shape)),
            np.asarray(dist).reshape(shape))


def geodesic_direct(lat, lon, az_deg, dist_m):
    """Ellipsoidal geodesic direct problem: returns (lat2, lon2).

    Inputs broadcast against each other; outputs have the broadcast shape.
    """
    lat, lon, az, dist = np.broadcast_arrays(
        *(np.asarray(v, dtype=np.float64) for v in (lat, lon, az_deg, dist_m)))
    lon2, lat2, _ = _GEOD.fwd(lon.ravel(), lat.ravel(), az.ravel(), dist.ravel())
    return np.asarray(lat2).reshape(az.shape), np.asarray(lon2).reshape(az.shape)
