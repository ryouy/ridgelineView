import numpy as np
import pytest
from synthetic import SyntheticStore, cone

from mountview.dem import DemSampler
from mountview.geodesy import geodesic_direct
from mountview.visibility import line_of_sight, VISIBLE, OCCLUDED, UNDETERMINED, NO_DATA

LAT0, LON0 = 37.5, 139.9


def pk(az, d):
    la, lo = geodesic_direct(LAT0, LON0, az, d)
    return float(la), float(lo)


def mk(*cones, base=0.0, nodata=None):
    fs = [cone(*c) for c in cones]
    return DemSampler(SyntheticStore(lambda la, lo: np.maximum.reduce([base + f(la, lo) for f in fs]), nodata_fn=nodata))


def test_clear_view_is_visible():
    pl, po = pk(90, 20_000)
    s = mk((pl, po, 1500.0, 4000.0))
    r = line_of_sight(s, LAT0, LON0, 1.5, pl, po, 1500.0)
    assert r.status == VISIBLE and r.confidence > 0.5
    assert r.distance_m == pytest.approx(20_000, abs=5) and r.azimuth_deg == pytest.approx(90, abs=0.01)


def test_ridge_between_occludes_and_is_located():
    pl, po = pk(90, 40_000)
    rl, ro = pk(90, 12_000)
    s = mk((pl, po, 1500.0, 4000.0), (rl, ro, 900.0, 3000.0))   # near ridge 900 m @12 km blocks 1500 m @40 km
    r = line_of_sight(s, LAT0, LON0, 1.5, pl, po, 1500.0)
    assert r.status == OCCLUDED
    assert r.occluder["distance_m"] == pytest.approx(12_000, abs=1_200)
    assert r.occluder["height_m"] > 700 and r.occluder["excess_m"] > 10


def test_low_ridge_beside_line_does_not_occlude():
    pl, po = pk(90, 40_000)
    rl, ro = pk(100, 12_000)                                     # ridge 10 deg off the line of sight
    s = mk((pl, po, 1500.0, 4000.0), (rl, ro, 900.0, 2000.0))
    assert line_of_sight(s, LAT0, LON0, 1.5, pl, po, 1500.0).status == VISIBLE


def test_earth_curvature_hides_low_distant_peak():
    # 100 m peak at 80 km over a sea-level plane: curvature drop ~ 502 m -> hidden by the "horizon"
    pl, po = pk(0, 80_000)
    s = mk((pl, po, 100.0, 3000.0))
    r = line_of_sight(s, LAT0, LON0, 1.5, pl, po, 100.0)
    assert r.status == OCCLUDED and 5_000 < r.occluder["distance_m"] < 70_000   # sea-level plane before the horizon


def test_grazing_line_is_undetermined():
    # ridge whose crest is within a few metres of the sight line -> must not be called visible/occluded
    pl, po = pk(90, 30_000)
    rl, ro = pk(90, 15_000)
    # sight line at 15 km (flat-ish, curvature aside): compute needed ridge height empirically
    from mountview.geodesy import geodetic_to_enu, enu_to_az_el_range
    e, n, u = geodetic_to_enu(pl, po, 1000.0, LAT0, LON0, 1.5)
    el = np.radians(enu_to_az_el_range(e, n, u)[1])
    e2, n2, u2 = geodetic_to_enu(rl, ro, 0.0, LAT0, LON0, 1.5)
    horiz = np.hypot(e2, n2)
    h_on_line = horiz * np.tan(el) + 1.5 + horiz**2 / (2 * 6371008.8)    # orthometric height on the sight line
    s = mk((pl, po, 1000.0, 4000.0), (rl, ro, float(h_on_line + 3.0), 1500.0))   # 3 m above line, tol 10 m
    r = line_of_sight(s, LAT0, LON0, 1.5, pl, po, 1000.0, tol_m=10.0)
    assert r.status == UNDETERMINED


def test_missing_data_reports_data_missing_not_visible():
    pl, po = pk(90, 20_000)
    gap = lambda la, lo: (np.abs(lo - (LON0 + 0.1)) < 0.03)         # DEM hole across the profile
    s = mk((pl, po, 1500.0, 4000.0), nodata=gap)
    r = line_of_sight(s, LAT0, LON0, 1.5, pl, po, 1500.0)
    assert r.status == NO_DATA and r.missing_fraction > 0.05


def test_occluded_even_with_missing_data_elsewhere():
    pl, po = pk(90, 40_000); rl, ro = pk(90, 12_000)
    gap = lambda la, lo: (np.abs(lo - (LON0 + 0.4)) < 0.05)
    s = mk((pl, po, 1500.0, 4000.0), (rl, ro, 900.0, 3000.0), nodata=gap)
    assert line_of_sight(s, LAT0, LON0, 1.5, pl, po, 1500.0).status == OCCLUDED


def test_summit_guard_prevents_self_occlusion():
    # observer on the summit cone's own slope: nearby cone surface must not occlude the summit
    pl, po = pk(90, 6_000)
    s = mk((pl, po, 1500.0, 7000.0))
    r = line_of_sight(s, LAT0, LON0, 215.8, pl, po, 1500.0)   # eye 1.5 m above the cone surface (214.3 m)
    assert r.status in (VISIBLE, UNDETERMINED)
