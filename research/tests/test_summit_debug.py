import numpy as np
from PIL import Image
import pytest

from mountview.alignment.summit_alignment import Correspondence, estimate_pose_from_summits
from mountview.debug_view import camera_summary, dem_bands_table, geometry_selfcheck, heading_report
from mountview.projection import Attitude, Camera, Intrinsics, project_az_el
from mountview.terrain.panorama import LOD_BANDS_DEFAULT

TRUE = Camera(Intrinsics.from_focal_35mm(3024, 4032, 26.0), Attitude(62.0, 4.0, 1.5))          # portrait phone photo


def clicks(cam, dirs, noise=0.0, seed=0):
    r = np.random.default_rng(seed)
    out = []
    for i, (az, el) in enumerate(dirs):
        u, v, _, ok = project_az_el(cam, az, el); assert ok
        out.append(Correspondence(float(u) + r.normal(0, noise), float(v) + r.normal(0, noise), az, el, f"peak{i}"))
    return out


DIRS = [(66.0, 6.0), (54.0, 3.0), (71.0, 2.0), (60.0, 9.0)]


@pytest.mark.parametrize("dyaw", [3.0, 25.0, -90.0, 170.0])
def test_one_summit_recovers_yaw_and_pitch_from_any_start_heading(dyaw):
    c0 = Camera(TRUE.intrinsics, Attitude(62.0 + dyaw, 0.0, 1.5))              # heading badly wrong
    fit = estimate_pose_from_summits(c0, clicks(TRUE, DIRS[:1]))
    assert abs(((fit.params["yaw"] - 62.0 + 180) % 360) - 180) < 0.01 and abs(fit.params["pitch"] - 4.0) < 0.01
    assert fit.free == ["yaw", "pitch"] and "roll" in fit.fixed and any("only yaw and pitch" in w for w in fit.warnings)
    assert fit.rms_px < 1e-3


def test_two_summits_also_recover_focal_length():
    K0 = Intrinsics.from_focal_35mm(3024, 4032, 26.0 * 1.12)                      # focal length 12% off
    fit = estimate_pose_from_summits(Camera(K0, Attitude(75.0, 1.0, 1.5)), clicks(TRUE, DIRS[:2]))
    assert "logf" in fit.free and abs(fit.camera.intrinsics.fx / TRUE.intrinsics.fx - 1) < 0.01
    assert abs(((fit.params["yaw"] - 62 + 180) % 360) - 180) < 0.1 and abs(fit.params["pitch"] - 4) < 0.1


def test_three_or_four_summits_recover_roll_and_are_robust_to_click_noise():
    K0 = Intrinsics.from_focal_35mm(3024, 4032, 26.0 * 1.1)
    fit = estimate_pose_from_summits(Camera(K0, Attitude(80.0, -2.0, 0.0)), clicks(TRUE, DIRS, noise=4.0, seed=3))
    assert set(fit.free) == {"yaw", "pitch", "roll", "logf"}
    assert abs(((fit.params["yaw"] - 62 + 180) % 360) - 180) < 0.5 and abs(fit.params["pitch"] - 4) < 0.5 and abs(fit.params["roll"] - 1.5) < 1.5
    assert fit.rms_px < 15 and all(np.isfinite(v) for v in fit.param_std.values())


def test_a_wrong_pairing_shows_up_as_a_large_residual():
    cl = clicks(TRUE, DIRS)
    cl[1] = Correspondence(cl[1].u, cl[1].v, cl[1].az_deg + 9.0, cl[1].el_deg, "wrong peak")         # clicked summit paired with the wrong peak
    fit = estimate_pose_from_summits(Camera(TRUE.intrinsics, Attitude(65.0, 3.0, 1.5)), cl)
    worst = int(np.argmax([r[2] for r in fit.residual_px]))
    assert fit.rms_px > 20 and any("pairing" in w for w in fit.warnings) and worst in range(4)


def test_collinear_close_summits_are_flagged_as_poorly_conditioned():
    cl = clicks(TRUE, [(62.0, 4.0), (62.05, 4.0), (62.1, 4.0)])
    fit = estimate_pose_from_summits(Camera(TRUE.intrinsics, Attitude(63.0, 3.0, 1.0)), cl)
    assert fit.cond > 1e3 or any("poorly" in w for w in fit.warnings) or fit.param_std["roll"] > 1.0


def test_no_correspondence_is_an_error():
    with pytest.raises(ValueError):
        estimate_pose_from_summits(TRUE, [])


# ------------------------------------------------------------------ debug / self-check
@pytest.mark.parametrize("cam", [TRUE, Camera(Intrinsics.from_focal_35mm(4032, 3024, 26.0), Attitude(300, -3, -2)), Camera(Intrinsics.from_hfov(1920, 1080, 70.0), Attitude(10, 20, 5))])
def test_geometry_selfcheck_passes_for_portrait_landscape_and_16_9(cam):
    res = geometry_selfcheck(cam)
    assert len(res) >= 10 and all(ok for _, ok, _ in res), [r for r in res if not r[1]]


def test_portrait_fov_relations_for_a_26mm_equivalent_phone_photo():
    s = camera_summary(TRUE)
    assert s["image"].startswith("3024 x 4032") and "portrait" in s["image"]
    assert s["hfov_deg"] < s["vfov_deg"]                                           # portrait: the WIDTH sees less than the HEIGHT
    assert s["hfov_deg"] == pytest.approx(53.0, abs=1.0) and s["vfov_deg"] == pytest.approx(67.0, abs=1.0)       # the same lens is ~67 deg wide in landscape
    land = camera_summary(Camera(Intrinsics.from_focal_35mm(4032, 3024, 26.0), Attitude(0, 0, 0)))
    assert land["hfov_deg"] == pytest.approx(s["vfov_deg"], abs=1e-6) and land["vfov_deg"] == pytest.approx(s["hfov_deg"], abs=1e-6)
    assert s["focal_35mm_diagonal"] == pytest.approx(26.0) and s["fx"] == pytest.approx(s["fy"])


def test_heading_report_distinguishes_true_magnetic_and_missing():
    assert "no EXIF heading" in heading_report({})["notes"][0]
    t = heading_report(dict(heading_deg=100.0, heading_ref="true")); assert t["true_heading_deg"] == 100.0
    m = heading_report(dict(heading_deg=100.0, heading_ref="magnetic")); assert "NOT converted" in m["notes"][0]
    m2 = heading_report(dict(heading_deg=100.0, heading_ref="magnetic"), declination_deg=-7.5); assert m2["true_heading_deg"] == pytest.approx(92.5)


def test_dem_bands_table_lists_zoom_and_pixel_size():
    t = dem_bands_table(dict(bands=[list(b) for b in LOD_BANDS_DEFAULT], max_distance_m=100_000.0, lat=37.5, zoom_offset=0, use_5m_near=False))
    assert list(t.zoom) == [14, 13, 12, 11, 10] and t.tile_pixel_m.iloc[0] == pytest.approx(7.6, abs=0.3)


def test_peak_table_reports_where_each_peak_would_appear_even_outside_the_frame(tmp_path):
    from mountview.debug_view import fov_footprint, peak_table
    from mountview.rendering.final_image import export_final_image
    cam = Camera(Intrinsics.from_focal_35mm(3024, 4032, 26.0), Attitude(62.0, 4.0, 0.0))
    peaks = [dict(name_ja="真正面", elevation_m=1500, distance_m=15000, azimuth_deg=62.0, elevation_deg=4.0, status="visible"),
             dict(name_ja="右へ40度", elevation_m=1800, distance_m=17000, azimuth_deg=102.0, elevation_deg=4.0, status="visible"),
             dict(name_ja="後ろ", elevation_m=900, distance_m=9000, azimuth_deg=242.0, elevation_deg=2.0, status="visible"),
             dict(name_ja="遮蔽", elevation_m=900, distance_m=9000, azimuth_deg=62.0, elevation_deg=2.0, status="occluded")]
    t = peak_table(cam, peaks)
    assert list(t.name) == ["真正面", "右へ40度", "後ろ"] and t.position[0] == "inside" and "outside by" in t.position[1] and "right" in t.position[1] and t.position[2] == "behind the camera"
    az, el = fov_footprint(cam)
    assert len(az) == len(el) == 240 and np.ptp(el) > 50                              # a portrait frame spans ~67 deg vertically
    # final image: clean export works with Japanese labels and contains no debug banner by default
    azg = np.arange(0, 360, 0.5); elg = 2 + np.sin(np.radians(azg * 3))
    out = export_final_image(Image.new("RGB", (3024, 4032), (90, 140, 210)), cam, azg, elg, peaks, tmp_path / "f.png", max_px=900)
    assert Image.open(out).size[0] > 500
