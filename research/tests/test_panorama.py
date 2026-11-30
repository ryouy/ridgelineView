import numpy as np
import pytest
from synthetic import SyntheticStore, cone

from mountview.geodesy import (geodesic_direct, geodetic_to_enu, enu_to_az_el_range)
from mountview.terrain import PanoramaParams, compute_panorama

LAT0, LON0 = 37.5, 139.9
BANDS = ((0.0, 10_000.0, 20.0, 14), (10_000.0, 60_000.0, 50.0, 13))


def test_flat_plane_skyline_is_geometric_horizon():
    # Constant-height plane, eye 2 m above it. On a curved earth the maximum
    # elevation angle occurs at d = sqrt(2*R*h) (~5.05 km) with dip ~ -sqrt(2h/R).
    R, h = 6371008.8, 2.0
    store = SyntheticStore(lambda la, lo: np.full(la.shape, 100.0))
    p = PanoramaParams(LAT0, LON0, camera_height_m=h, observer_ground_m=100.0,
                       max_distance_m=20_000, az_step_deg=10.0, bands=BANDS)
    r = compute_panorama(p, store)
    assert np.all(r.max_elev_deg < 0)
    assert np.allclose(r.dist_at_max_m, np.sqrt(2 * R * h), atol=100.0)
    dip_deg = np.degrees(np.sqrt(2 * h / R))
    assert np.allclose(r.max_elev_deg, -dip_deg, rtol=0.05)


def test_flat_earth_mode_flat_plane_farthest_sample_wins():
    store = SyntheticStore(lambda la, lo: np.full(la.shape, 100.0))
    p = PanoramaParams(LAT0, LON0, camera_height_m=2.0, observer_ground_m=100.0,
                       max_distance_m=5_000, az_step_deg=90.0, bands=BANDS, curvature="none")
    r = compute_panorama(p, store)
    # flat earth: el = atan(-h/d) increases toward 0 with distance -> farthest sample
    assert np.allclose(r.dist_at_max_m, 5_000.0)
    assert np.allclose(r.max_elev_deg, -np.degrees(np.arctan(2.0 / 5_000.0)), rtol=1e-6)


def test_single_cone_peak_angle_and_azimuth():
    # peak 2000 m high, 30 km due east (az 90), narrow enough to be resolved
    d = 30_000.0
    plat, plon = geodesic_direct(LAT0, LON0, 90.0, d)
    store = SyntheticStore(cone(float(plat), float(plon), 2000.0, 8_000.0))
    p = PanoramaParams(LAT0, LON0, camera_height_m=0.0, observer_ground_m=0.0,
                       max_distance_m=60_000, az_step_deg=0.5, bands=BANDS)
    r = compute_panorama(p, store)
    i = int(np.nanargmax(r.max_elev_deg))
    assert r.azimuth_deg[i] == pytest.approx(90.0, abs=0.5)
    e, n, u = geodetic_to_enu(float(plat), float(plon), 2000.0, LAT0, LON0, 0.0)
    _, el_expected, _ = enu_to_az_el_range(e, n, u)
    # sampling is on a 50 m grid; the true summit is slightly off-grid
    assert r.max_elev_deg[i] == pytest.approx(float(el_expected), abs=0.05)
    # opposite direction (west) sees nothing above horizon
    j = int(np.argmin(np.abs(r.azimuth_deg - 270.0)))
    assert r.max_elev_deg[j] < 0.0


def test_curvature_lowers_far_peak_and_flat_overestimates():
    d = 50_000.0
    plat, plon = geodesic_direct(LAT0, LON0, 0.0, d)
    store = SyntheticStore(cone(float(plat), float(plon), 1500.0, 5_000.0))
    kw = dict(camera_height_m=0.0, observer_ground_m=0.0, max_distance_m=60_000,
              az_step_deg=1.0, bands=BANDS)
    ecef = compute_panorama(PanoramaParams(LAT0, LON0, curvature="ecef", **kw), store)
    flat = compute_panorama(PanoramaParams(LAT0, LON0, curvature="none", **kw), store)
    ref = compute_panorama(PanoramaParams(LAT0, LON0, curvature="ecef", refraction_k=0.13, **kw), store)
    i = 0  # az 0
    drop_deg = np.degrees(d / (2 * 6371008.8))  # d/(2R) in rad
    assert flat.max_elev_deg[i] - ecef.max_elev_deg[i] == pytest.approx(drop_deg, rel=0.1)
    # refraction raises the apparent peak by ~k of the curvature drop
    assert ref.max_elev_deg[i] - ecef.max_elev_deg[i] == pytest.approx(0.13 * drop_deg, rel=0.15)


def test_nearer_ridge_occludes_farther_peak():
    # near ridge (10 km, 800 m) vs far peak (40 km, 1000 m) at same azimuth:
    # angular height near ~4.5deg > far ~1.4deg -> skyline is the near ridge
    n_lat, n_lon = geodesic_direct(LAT0, LON0, 45.0, 10_000.0)
    f_lat, f_lon = geodesic_direct(LAT0, LON0, 45.0, 40_000.0)
    near = cone(float(n_lat), float(n_lon), 800.0, 3_000.0)
    far = cone(float(f_lat), float(f_lon), 1000.0, 6_000.0)
    store = SyntheticStore(lambda la, lo: np.maximum(near(la, lo), far(la, lo)))
    p = PanoramaParams(LAT0, LON0, camera_height_m=0.0, observer_ground_m=0.0,
                       max_distance_m=60_000, az_step_deg=0.5, bands=BANDS)
    r = compute_panorama(p, store)
    i = int(np.argmin(np.abs(r.azimuth_deg - 45.0)))
    assert r.dist_at_max_m[i] == pytest.approx(10_000.0, abs=200)


def test_missing_data_is_nan_not_zero():
    # sea (no data) to the south, flat 50 m land elsewhere
    store = SyntheticStore(lambda la, lo: np.full(la.shape, 50.0),
                           nodata_fn=lambda la, lo: la < LAT0 - 0.0005)
    p = PanoramaParams(LAT0, LON0, camera_height_m=1.5, observer_ground_m=50.0,
                       max_distance_m=5_000, az_step_deg=45.0, bands=BANDS)
    r = compute_panorama(p, store)
    south = int(np.argmin(np.abs(r.azimuth_deg - 180.0)))
    assert r.missing_fraction[south] > 0.9
    north = int(np.argmin(np.abs(r.azimuth_deg - 0.0)))
    assert r.missing_fraction[north] == 0.0
    assert r.stats["mean_missing_fraction"] > 0.0


def test_azimuth_wraparound_covers_0_to_360():
    store = SyntheticStore(lambda la, lo: np.full(la.shape, 0.0))
    p = PanoramaParams(LAT0, LON0, observer_ground_m=0.0, camera_height_m=1.0,
                       max_distance_m=1_000, az_step_deg=0.5, bands=BANDS)
    r = compute_panorama(p, store)
    assert r.azimuth_deg[0] == 0.0 and r.azimuth_deg[-1] == 359.5 and r.n_azimuth == 720
