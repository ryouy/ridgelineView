"""Summit under-sampling study code (refine), robust visibility and near-field diagnostics. Synthetic terrain only."""
import numpy as np
import pytest

from mountview.dem.tiles import DemSampler
from mountview.geodesy import geodetic_to_enu
from mountview.terrain import PanoramaParams, compute_panorama
from mountview.terrain.diagnostics import near_field_mask, near_field_report
from mountview.terrain.refine import inject_nominal_elevation, refine_adaptive_alongray, refine_at_candidates
from mountview.terrain.synthetic_terrain import FunctionStore, summit_at
from mountview.visibility import line_of_sight, line_of_sight_robust

LAT0, LON0 = 36.0, 138.0


def apex_height(d_m, deg=1.5, eye=1.5):
    return d_m * np.tan(np.radians(deg)) + d_m ** 2 / (2 * 6371008.8) + eye


def angle_to(lat, lon, h, eye=1.5):
    e, n, u = geodetic_to_enu(lat, lon, h, LAT0, LON0, eye)
    return float(np.degrees(np.arctan2(u, np.hypot(e, n))))


def single_summit(sigma=30.0, dist=30_000.0, phase_az=0.05, reduce="point"):
    az = 123.4 + phase_az                      # summit midway between two 0.1 deg rays: worst case for azimuth sampling
    s = summit_at(LAT0, LON0, az, dist, apex_height(dist), sigma, "t")
    return s, FunctionStore([s], 0.0, reduce, tmp="/tmp/mv_test_func")


def params(d=35_000.0, step=0.1):
    return PanoramaParams(LAT0, LON0, camera_height_m=1.5, observer_ground_m=0.0, max_distance_m=d, az_step_deg=step)


def window_max(res, s, step=0.1):
    from mountview.geodesy import geodesic_inverse
    a, _ = geodesic_inverse(LAT0, LON0, s.lat, s.lon)
    b = int(round((a % 360) / step))
    return float(np.nanmax(res.max_elev_deg[[(b + k) % res.n_azimuth for k in range(-2, 3)]]))


def test_point_sampling_underestimates_narrow_summit_and_local_refinement_recovers():
    s, store = single_summit()
    res = compute_panorama(params(), store)
    truth = angle_to(s.lat, s.lon, s.height_m)
    under = truth - window_max(res, s)
    assert under > 0.1                                    # a clear, measurable under-estimate (degrees)
    cand = [dict(latitude=s.lat, longitude=s.lon, elevation_m=s.height_m)]
    res2, info = refine_at_candidates(res, DemSampler(store), LAT0, LON0, cand, radius_m=200, step_m=4)
    assert truth - window_max(res2, s) < 0.05 * under + 0.01     # DEM-limited recovery
    assert info["accepted"] == 1 and np.all((res2.max_elev_deg >= res.max_elev_deg) | np.isnan(res.max_elev_deg))   # never lowers a bin


def test_refinement_uses_dem_not_the_nominal_elevation():
    s, store = single_summit()
    res = compute_panorama(params(), store)
    truth = angle_to(s.lat, s.lon, s.height_m)
    wrong = [dict(latitude=s.lat, longitude=s.lon, elevation_m=s.height_m + 300.0)]       # DB claims +300 m
    res_dem, info = refine_at_candidates(res, DemSampler(store), LAT0, LON0, wrong, radius_m=200, step_m=4)
    assert window_max(res_dem, s) <= truth + 1e-6                 # DEM-only: cannot overshoot the true summit
    res_bad = inject_nominal_elevation(res, LAT0, LON0, wrong)    # negative control: nominal injection overshoots
    assert window_max(res_bad, s) > truth + 0.2
    # strict gate skips the inconsistent candidate (and reports the potential under-estimate as a diagnostic only)
    res_gate, info_g = refine_at_candidates(res, DemSampler(store), LAT0, LON0, wrong, radius_m=200, step_m=4, nominal_tol_m=20.0)
    assert info_g["skipped_inconsistent"] == 1 and np.allclose(np.nan_to_num(res_gate.max_elev_deg), np.nan_to_num(res.max_elev_deg))
    assert info_g["candidates"][0]["diff_m"] > 250


def test_position_error_inside_patch_is_tolerated_outside_is_not():
    s, store = single_summit(sigma=60.0)
    res = compute_panorama(params(), store)
    truth = angle_to(s.lat, s.lon, s.height_m)
    sm = DemSampler(store)
    base_under = truth - window_max(res, s)
    for off_m, ok in ((100.0, True), (400.0, False)):
        c = [dict(latitude=s.lat + off_m / 111132.0, longitude=s.lon, elevation_m=s.height_m)]
        r, _ = refine_at_candidates(res, sm, LAT0, LON0, c, radius_m=200, step_m=4)
        assert ((truth - window_max(r, s)) < 0.1 * base_under + 0.01) == ok


def test_max_pyramid_is_at_least_the_point_pyramid():
    s, _ = single_summit()
    pt, mx = FunctionStore([s], 0.0, "point", tmp="/tmp/mv_t1"), FunctionStore([s], 0.0, "max", tmp="/tmp/mv_t2")
    for z in (10, 12, 14):
        from mountview.dem.tiles import lonlat_to_tile
        tx, ty = lonlat_to_tile(s.lon, s.lat, z)
        a, b = pt.get("dem_png", z, int(tx), int(ty)), mx.get("dem_png", z, int(tx), int(ty))
        assert np.all(b >= a - 1e-3) and b.max() > a.max() - 1e-3


def test_adaptive_never_lowers_and_reports_cost():
    s, store = single_summit(sigma=100.0, dist=8_000.0)
    p = params(10_000.0)
    res = compute_panorama(p, store)
    out, info = refine_adaptive_alongray(res, DemSampler(store), p, top_k=2)
    assert np.all((out.max_elev_deg >= res.max_elev_deg - 1e-12) | np.isnan(res.max_elev_deg)) and info["samples"] > 0


# ------------------------------------------------------------------ robust LOS
def ridge_world(ridge_h):
    """Observer at 0 m; a Gaussian ridge-summit at 10 km (height ridge_h); target summit at 20 km is added as another Summit."""
    ridge = summit_at(LAT0, LON0, 90.0, 10_000.0, ridge_h, 800.0, "ridge")
    target = summit_at(LAT0, LON0, 90.0, 20_000.0, 800.0, 400.0, "target")
    return ridge, target, FunctionStore([ridge, target], 0.0, "point", tmp="/tmp/mv_t3")


def los_for(store, target, elev, robust=False, **kw):
    sm = DemSampler(store)
    f = line_of_sight_robust if robust else line_of_sight
    return f(sm, LAT0, LON0, 1.5, target.lat, target.lon, elev, **kw)


def find_elev_for_excess(store, target, excess_m):
    """Nominal target elevation that makes the worst terrain sit `excess_m` above the sight line."""
    lo, hi = 100.0, 2000.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        ex = los_for(store, target, mid).max_excess_m
        lo, hi = (mid, hi) if ex > excess_m else (lo, mid)     # higher target -> smaller excess
    return 0.5 * (lo + hi)


def test_robust_los_clear_cases_keep_their_class_and_grazing_becomes_undetermined():
    ridge, target, store = ridge_world(ridge_h=700.0)
    e_occ = find_elev_for_excess(store, target, +80.0)
    e_vis = find_elev_for_excess(store, target, -80.0)
    e_graz = find_elev_for_excess(store, target, +12.0)      # nominal verdict: occluded by only 2 m beyond the 10 m tolerance
    assert los_for(store, target, e_occ).status == "occluded" and los_for(store, target, e_occ, True).status == "occluded"
    assert los_for(store, target, e_vis).status == "visible" and los_for(store, target, e_vis, True).status == "visible"
    plain = los_for(store, target, e_graz)
    rob = los_for(store, target, e_graz, True)
    assert plain.status == "occluded" and rob.status == "undetermined" and rob.changed
    assert rob.statuses["nominal"] == "occluded" and "elev_plus" in rob.statuses
    assert rob.confidence <= 0.25


def test_robust_never_flips_to_the_opposite_class():
    ridge, target, store = ridge_world(ridge_h=700.0)
    for ex in (-30, -12, -5, 5, 12, 30):
        e = find_elev_for_excess(store, target, ex)
        r = los_for(store, target, e, True)
        assert not ({r.base.status, r.status} == {"visible", "occluded"})


# ------------------------------------------------------------------ near-field diagnostics
def test_near_field_mask_flags_azimuths_dominated_by_close_terrain():
    near = summit_at(LAT0, LON0, 200.0, 60.0, 40.0, 25.0, "hillside")       # a 40 m high knoll 60 m away to the SSW
    store = FunctionStore([near], 0.0, "point", tmp="/tmp/mv_t4")
    res = compute_panorama(params(5_000.0, 1.0), store)
    m = near_field_mask(res, 200.0)
    rep = near_field_report(res, 200.0)
    assert m.any() and m[200] and not m[20] and rep["n_near_dominated"] == int(m.sum()) and rep["max_el_near_deg"] > 20
    open_ground = compute_panorama(params(5_000.0, 1.0), FunctionStore([], 0.0, "point", tmp="/tmp/mv_t5"))
    assert not near_field_mask(open_ground, 200.0).any()


def test_missing_azimuth_ranges_circular_and_complete_cases():
    from mountview.terrain.diagnostics import missing_azimuth_ranges
    store = FunctionStore([], 0.0, "point", tmp="/tmp/mv_t6")
    res = compute_panorama(params(5_000.0, 1.0), store)
    assert missing_azimuth_ranges(res) == []
    el = res.max_elev_deg.copy(); mf = res.missing_fraction.copy()
    el[[358, 359, 0, 1]] = np.nan; mf[[358, 359, 0, 1]] = 1.0                 # a gap straddling north
    el[100:104] = np.nan; mf[100:104] = 0.9
    from dataclasses import replace
    out = missing_azimuth_ranges(replace(res, max_elev_deg=el, missing_fraction=mf))
    assert len(out) == 2 and any(abs(r["az_from"] - 358) < 1e-9 and abs(r["az_to"] - 2) < 1e-9 for r in out)
    assert any(abs(r["az_from"] - 100) < 1e-9 and abs(r["az_to"] - 104) < 1e-9 for r in out)


# ------------------------------------------------------------------ uncertainty-aware near-field weights
def test_near_field_weights_are_continuous_monotone_and_never_zero():
    from mountview.terrain.diagnostics import near_field_weights
    d = np.array([20.0, 50.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 20_000.0, np.nan])
    w = near_field_weights(d, f_px=3000.0, scale_px=6.4, sigma_h_m=4.0)
    assert np.all(np.diff(w[:-1]) > 0) and np.all(w > 0) and w[-1] == 1.0
    assert w[1] < 0.01 and 0.03 < w[3] < 0.12 and 0.3 < w[5] < 0.6 and w[7] > 0.98        # a hill 1-2 km away is NOT excluded
    assert near_field_weights(1000.0, 3000.0, 6.4, sigma_h_m=0.0) == pytest.approx(1.0)  # no assumed uncertainty -> full weight


def test_near_field_segments_report_reason_distance_and_nearby_peaks():
    from mountview.terrain.diagnostics import near_field_segments
    near = summit_at(LAT0, LON0, 200.0, 60.0, 40.0, 25.0, "knoll")
    res = compute_panorama(params(5_000.0, 1.0), FunctionStore([near], 0.0, "point", tmp="/tmp/mv_t7"))
    peaks = [dict(name_ja="近くの丘", distance_m=1500.0, azimuth_deg=200.0, elevation_deg=9.0, status="visible"), dict(name_ja="遠い山", distance_m=40_000.0, azimuth_deg=200.0, elevation_deg=2.0, status="visible")]
    seg = near_field_segments(res, 3000.0, 6.4, 4.0, 0.5, peaks=peaks)
    assert len(seg) >= 1 and seg[0]["min_distance_m"] < 100 and "away" in seg[0]["reason"]
    names = [p["name"] for p in seg[0]["nearby_peaks_inside"]]
    assert "近くの丘" in names and "遠い山" not in names                  # the genuine nearby mountain is surfaced, not hidden
    assert near_field_segments(compute_panorama(params(5_000.0, 1.0), FunctionStore([], 0.0, "point", tmp="/tmp/mv_t8")), 3000.0, 6.4) == []


def test_auto_align_with_near_field_weighting_survives_a_wrong_near_spike():
    """The terrain model contains a tall spike 80 m from the observer (DEM artefact) that the photo does not show."""
    import sys
    sys.path.insert(0, "tests")
    from mountview.photo_alignment import auto_align
    from mountview.projection import Attitude, Camera, Intrinsics, skyline_columns
    from mountview.skyline import SkylineDetection
    AZ = np.arange(0, 360, 0.1)
    r = np.random.default_rng(0)
    el = 2 + sum(a * np.sin(np.radians(f * AZ + ph)) for a, f, ph in zip((1.2, .6, .4, .25), (3, 7.3, 19.1, 41.0), r.uniform(0, 360, 4)))
    true_cam = Camera(Intrinsics.from_hfov(1200, 900, 60.0), Attitude(31.0, 3.0, 1.0))
    v = skyline_columns(true_cam, AZ, el); ok = np.isfinite(v)
    det = SkylineDetection("oracle", 1200, 900, v, ok.astype(float), ok)
    el_model = el.copy(); dist = np.full_like(AZ, 20_000.0)
    sel = (AZ > 24) & (AZ < 34)
    el_model[sel] += 12.0; dist[sel] = 80.0                                  # spurious near-field spike in the MODEL only
    cam0 = Camera(Intrinsics.from_hfov(1200, 900, 66.0), Attitude(35.0, 0.0, 0.0))
    plain = auto_align(None, cam0, AZ, el_model, dist_m=dist, detection=det, stage=3)
    weighted = auto_align(None, cam0, AZ, el_model, dist_m=dist, detection=det, stage=3, near_field_sigma_h_m=4.0)
    e_w = abs(weighted.estimated_camera.attitude.yaw_deg - 31) + abs(weighted.estimated_camera.attitude.pitch_deg - 3)
    e_p = abs(plain.estimated_camera.attitude.yaw_deg - 31) + abs(plain.estimated_camera.attitude.pitch_deg - 3)
    assert e_w < 0.2 and e_w < e_p + 1e-9
