import time

import numpy as np
import pytest
from PIL import Image

from mountview.alignment.summit_alignment import Correspondence
from mountview.notebook_ui import ManualAligner
from mountview.projection import Attitude, Camera, Intrinsics
from mountview.skyline.annotation_tool import parse_summit_pairs, summit_click_html


def make(portrait=True):
    az = np.arange(0, 360, 0.1); el = 2 + 1.2 * np.sin(np.radians(az * 3)) + 0.6 * np.sin(np.radians(az * 7.3))
    W, H = (3024, 4032) if portrait else (4032, 3024)
    photo = Image.new("RGB", (W, H), (100, 150, 220))
    cam = Camera(Intrinsics.from_focal_35mm(W, H, 26.0), Attitude(40, 3, 0))
    peaks = [dict(azimuth_deg=40 + d, elevation_deg=3 + 0.2 * i, name_ja=f"山{i}", elevation_m=1000 + 80 * i, distance_m=15000 + 900 * i, status="visible") for i, d in enumerate(np.linspace(-15, 15, 9))]
    return photo, cam, az, el, np.full_like(az, 20000.0), peaks


def test_manual_aligner_updates_fast_and_keeps_widgets_consistent():
    photo, cam, az, el, dist, peaks = make()
    ui = ManualAligner(photo, cam, az, el, dist, peaks)
    assert not ui.touched and len(ui.img.value) > 1000
    ts = []
    for k in range(20):
        t = time.perf_counter(); ui.yaw.value = 40 + 0.3 * (k + 1); ts.append(time.perf_counter() - t)
    assert ui.touched and float(np.median(ts)) < 0.15                              # a slider event redraws in well under 150 ms
    assert ui.camera.attitude.yaw_deg == pytest.approx(40 + 0.3 * 20)
    ui.hfov.value = 40.0                                                            # focal length follows the field of view
    assert ui.camera.intrinsics.focal_35mm_equiv() == pytest.approx(ui.f35.value, abs=0.05)
    ui.f35.value = 52.0
    assert ui.hfov.value == pytest.approx(Intrinsics.from_focal_35mm(3024, 4032, 52.0).hfov_deg, abs=0.02)
    s = ui.state()
    assert s["observer_height_is_first_order_approx"] and s["user_adjusted"] and s["hfov_deg"] < s["vfov_deg"]            # portrait


def test_observer_height_shifts_far_terrain_down_without_recompute():
    photo, cam, az, el, dist, peaks = make(portrait=False)
    ui = ManualAligner(photo, cam, az, el, dist, peaks)
    el0 = ui.adjusted()[0].copy()
    ui.dh.value = 20.0
    el1, pk1 = ui.adjusted()
    assert np.allclose(el0 - el1, np.degrees(20.0 / 20000.0)) and pk1[0]["elevation_deg"] < peaks[0]["elevation_deg"]


def test_reset_and_apply_buttons_restore_cameras():
    photo, cam, az, el, dist, peaks = make()
    other = Camera(cam.intrinsics, Attitude(77.0, -2.0, 1.0))
    ui = ManualAligner(photo, cam, az, el, dist, peaks, auto_cam=other)
    ui.set_camera(other); assert ui.camera.attitude.yaw_deg == pytest.approx(77.0)
    ui.set_camera(cam); assert ui.camera.attitude.yaw_deg == pytest.approx(40.0)


def test_summit_tool_html_and_pair_parsing():
    photo, cam, az, el, dist, peaks = make()
    cands = [dict(index=i, name=p["name_ja"], elevation_m=p["elevation_m"], distance_m=p["distance_m"], az_deg=p["azimuth_deg"], el_deg=p["elevation_deg"], u=100.0 * i, v=500.0) for i, p in enumerate(peaks)]
    html = summit_click_html(photo, cands)
    assert "mv_save_summits" in html and "山0" in html and "canvas" in html
    pairs = parse_summit_pairs('{"pairs":[{"x":10.5,"y":20,"peak_index":3,"name":"山3"}],"width":3024,"height":4032}')
    assert pairs == [dict(x=10.5, y=20.0, peak_index=3)]
