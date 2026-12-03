import numpy as np
import pytest

from mountview.dem.tiles import (decode_dem_png, encode_dem_png, lonlat_to_tile,
                                 tile_to_lonlat, lonlat_to_pixel, pixel_to_lonlat)
from mountview.geodesy import (geodetic_to_ecef, ecef_to_geodetic, geodetic_to_enu,
                               enu_to_az_el_range, geodesic_inverse, wrap_azimuth_deg,
                               MEAN_EARTH_RADIUS)


# ---- tiles ----
def test_known_tile():
    # z0 has a single tile; z1 splits at lon 0 / lat 0
    assert tuple(int(v) for v in lonlat_to_tile(10.0, 10.0, 0)) == (0, 0)
    assert tuple(int(v) for v in lonlat_to_tile(-90.0, 45.0, 1)) == (0, 0)
    assert tuple(int(v) for v in lonlat_to_tile(90.0, -45.0, 1)) == (1, 1)
    # a point just inside the NW corner of GSI's documented tile 14/14547/6463
    lon, lat = tile_to_lonlat(14547, 6463, 14)
    x, y = lonlat_to_tile(lon + 1e-6, lat - 1e-6, 14)
    assert (int(x), int(y)) == (14547, 6463)
    assert 139 < lon < 141 and 35 < lat < 36  # Tokyo Bay area

def test_tile_roundtrip():
    lon, lat = 139.9299, 37.4877
    px, py = lonlat_to_pixel(lon, lat, 14)
    lon2, lat2 = pixel_to_lonlat(px, py, 14)
    assert abs(lon2 - lon) < 1e-9 and abs(lat2 - lat) < 1e-9
    x, y = lonlat_to_tile(lon, lat, 14)
    nlon, nlat = tile_to_lonlat(x, y, 14)
    assert nlon <= lon and nlat >= lat

def test_decode_spec_values():
    rgb = np.zeros((1, 5, 3), np.uint8)
    rgb[0, 0] = (0, 0, 100)            # 1.00 m
    rgb[0, 1] = (128, 0, 0)            # invalid
    rgb[0, 2] = (255, 255, 255)        # n=2^24-1 -> -0.01 m
    rgb[0, 3] = (0, 0, 0)              # 0 m is a *valid* 0.0
    rgb[0, 4] = (1, 0, 0)              # 655.36 m
    h = decode_dem_png(rgb)[0]
    assert h[0] == pytest.approx(1.0)
    assert np.isnan(h[1])
    assert h[2] == pytest.approx(-0.01)
    assert h[3] == 0.0
    assert h[4] == pytest.approx(655.36)

def test_encode_decode_roundtrip_with_negative_and_nan():
    h = np.array([[-12.34, 0.0, 3776.0, np.nan]], dtype=np.float32)
    back = decode_dem_png(encode_dem_png(h))
    assert np.allclose(back[0, :3], h[0, :3], atol=0.006)
    assert np.isnan(back[0, 3])

# ---- geodesy ----
def test_ecef_roundtrip():
    lat, lon, h = 37.4877, 139.9299, 212.0
    x, y, z = geodetic_to_ecef(lat, lon, h)
    lat2, lon2, h2 = ecef_to_geodetic(x, y, z)
    assert abs(lat2 - lat) < 1e-10 and abs(lon2 - lon) < 1e-10 and abs(h2 - h) < 1e-5

def test_known_ecef():
    x, y, z = geodetic_to_ecef(0, 0, 0)
    assert x == pytest.approx(6378137.0) and abs(y) < 1e-6 and abs(z) < 1e-6
    x, y, z = geodetic_to_ecef(90, 0, 0)
    assert z == pytest.approx(6356752.314245, abs=1e-5)

def test_enu_cardinal_directions():
    lat0, lon0 = 37.0, 139.0
    e, n, u = geodetic_to_enu(lat0, lon0 + 0.01, 0, lat0, lon0, 0)
    az, el, _ = enu_to_az_el_range(e, n, u)
    assert az == pytest.approx(90.0, abs=0.01)
    e, n, u = geodetic_to_enu(lat0 + 0.01, lon0, 0, lat0, lon0, 0)
    az, _, _ = enu_to_az_el_range(e, n, u)
    assert az == pytest.approx(0.0, abs=0.01) or az == pytest.approx(360.0, abs=0.01)
    e, n, u = geodetic_to_enu(lat0, lon0, 100, lat0, lon0, 0)
    assert u == pytest.approx(100.0, abs=1e-6) and abs(e) < 1e-6 and abs(n) < 1e-6

def test_azimuth_wrap():
    assert wrap_azimuth_deg(-10.0) == 350.0
    assert wrap_azimuth_deg(360.0) == 0.0
    assert wrap_azimuth_deg(725.0) == 5.0

def test_vs_geographiclib():
    from geographiclib.geodesic import Geodesic
    lat1, lon1, lat2, lon2 = 37.4877, 139.9299, 36.2378, 137.9719  # Aizu -> Yarigatake area
    g = Geodesic.WGS84.Inverse(lat1, lon1, lat2, lon2)
    az, d = geodesic_inverse(lat1, lon1, lat2, lon2)
    assert d == pytest.approx(g["s12"], abs=1e-3)
    assert az == pytest.approx(g["azi1"] % 360, abs=1e-6)

def test_curvature_drop_matches_d2_over_2R():
    # target at same ellipsoidal height far away appears below horizontal by ~ d^2/(2R)
    lat0, lon0, d = 0.0, 0.0, 50_000.0
    dlon = np.degrees(d / 6378137.0)
    e, n, u = geodetic_to_enu(0.0, dlon, 0.0, lat0, lon0, 0.0)
    drop = -u
    assert drop == pytest.approx(d**2 / (2 * 6378137.0), rel=0.01)


def test_geoid_known_value_aizu():
    from mountview.geodesy.geoid import geoid_height_exact
    try:
        n = float(geoid_height_exact(37.4877, 139.9299))
    except Exception as e:  # grid download needs network
        pytest.skip(f"geoid grid unavailable: {e}")
    assert 40.0 < n < 45.0  # GSIGEO2011 around Aizu ~ +42.5 m
