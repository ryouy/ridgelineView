"""Photo loading / EXIF / adjustment / overlay / synthetic photo / error diagnosis tests."""
import io
import json
import math

import numpy as np
import pytest
from PIL import ExifTags, Image

from mountview.alignment.errors import decompose_residual, skyline_errors
from mountview.photo import PhotoError, PhotoMeta, estimate_intrinsics, load_image
from mountview.photo.adjustment import adjustment_dict, load_adjustment, save_adjustment
from mountview.photo.synthetic import render_synthetic_photo
from mountview.projection import Attitude, BrownConrady, Camera, Intrinsics
from mountview.rendering.overlay import figure_to_array, render_overlay


def jpeg_bytes(w=300, h=200, exif=None, color=(40, 90, 160), mark=None, fmt="JPEG"):
    im = Image.new("RGB", (w, h), color)
    if mark:
        for x in range(mark[0], mark[0] + 20):
            for y in range(mark[1], mark[1] + 20):
                im.putpixel((x, y), (255, 0, 0))
    b = io.BytesIO()
    im.save(b, fmt, **({"exif": exif} if exif is not None else {}))
    return b.getvalue()


def make_exif(orientation=None, gps=None, f35=None, focal=None, model=None, heading=None, heading_ref="T"):
    ex = Image.Exif()
    if orientation is not None:
        ex[0x0112] = orientation
    if model:
        ex[0x0110] = model
    sub = ex.get_ifd(ExifTags.IFD.Exif)
    if f35 is not None:
        sub[0xA405] = f35
    if focal is not None:
        sub[0x920A] = focal
    if gps is not None:
        g = ex.get_ifd(ExifTags.IFD.GPSInfo)
        g[1], g[2], g[3], g[4] = gps[0], gps[1], gps[2], gps[3]
        if heading is not None:
            g[16], g[17] = heading_ref, heading
    return ex


GPS_AIZU = ("N", (37.0, 29.0, 15.72), "E", (139.0, 55.0, 47.64))


# ------------------------------------------------------------------ loading / EXIF
def test_no_exif_image_loads_with_empty_metadata():
    p = load_image(jpeg_bytes())
    assert p.size == (300, 200) and p.meta.values.get("lat") is None and p.meta.get("focal_length_35mm_mm") is None
    K, info, warns = estimate_intrinsics(p.meta, *p.size)
    assert info["source"] == "assumed" and warns and K.hfov_deg == pytest.approx(65.0, abs=1e-6)


def test_gps_only_image():
    p = load_image(jpeg_bytes(exif=make_exif(gps=GPS_AIZU)))
    assert p.meta.values["lat"] == pytest.approx(37.0 + 29 / 60 + 15.72 / 3600)
    assert p.meta.values["lon"] == pytest.approx(139.0 + 55 / 60 + 47.64 / 3600)
    assert p.meta.source["lat"] == "exif" and p.meta.get("focal_length_35mm_mm") is None and p.meta.get("heading_deg") is None


def test_exif_focal_and_heading_provenance():
    ex = make_exif(gps=GPS_AIZU, f35=26, focal=5.1, model="iPhone 99", heading=123.4, heading_ref="M")
    p = load_image(jpeg_bytes(w=400, h=300, exif=ex))
    assert p.meta.values["focal_length_35mm_mm"] == 26 and p.meta.values["device_model"] == "iPhone 99"
    assert p.meta.values["heading_ref"] == "magnetic" and p.meta.values["heading_deg"] == pytest.approx(123.4)
    K, info, _ = estimate_intrinsics(p.meta, *p.size)
    assert info["source"] == "exif->estimated" and K.focal_35mm_equiv() == pytest.approx(26.0, rel=1e-9)
    # user value wins and is labelled as such
    K2, info2, _ = estimate_intrinsics(p.meta, *p.size, hfov_deg=70)
    assert info2["source"] == "user" and K2.hfov_deg == pytest.approx(70, abs=1e-9)


@pytest.mark.parametrize("tag, upright_size, corner", [
    (1, (300, 200), (10, 10)),
    (3, (300, 200), (300 - 30, 200 - 30)),     # rotated 180: marker moves to the opposite corner
    (6, (200, 300), (200 - 30, 10)),           # stored image must be rotated 90 deg clockwise
    (8, (200, 300), (10, 300 - 30)),           # 90 deg counter-clockwise
])
def test_exif_orientation_applied(tag, upright_size, corner):
    p = load_image(jpeg_bytes(300, 200, exif=make_exif(orientation=tag), mark=(10, 10)))
    assert p.size == upright_size and p.orientation_applied == tag and p.stored_size == (300, 200)
    arr = np.asarray(p.image)
    x, y = corner[0] + 10, corner[1] + 10
    assert arr[y, x, 0] > 200 and arr[y, x, 2] < 80      # the red marker landed where the rotation says


def test_invalid_files_raise_photo_error():
    for bad in (b"", b"not an image at all", b"\xff\xd8\xff\xe0garbage"):
        with pytest.raises(PhotoError):
            load_image(bad)
    with pytest.raises(PhotoError):
        load_image("/definitely/not/here.jpg")
    good = jpeg_bytes(200, 200)
    with pytest.raises(PhotoError):
        load_image(good[: len(good) // 3])                # truncated file


def test_bad_gps_values_are_ignored_with_warning():
    p = load_image(jpeg_bytes(exif=make_exif(gps=("N", (0.0, 0.0, 0.0), "E", (0.0, 0.0, 0.0)))))
    assert p.meta.values.get("lat") is None and any("(0, 0)" in w for w in p.meta.warnings)
    p = load_image(jpeg_bytes(exif=make_exif(gps=("N", (95.0, 0.0, 0.0), "E", (10.0, 0.0, 0.0)))))
    assert p.meta.values.get("lat") is None and any("out of range" in w for w in p.meta.warnings)


def test_png_and_downscale():
    p = load_image(jpeg_bytes(800, 600, fmt="PNG"), max_pixels=100_000)
    assert p.size[0] * p.size[1] <= 100_000 * 1.01 and p.meta.values["downscale"] < 1
    assert abs(p.size[0] / p.size[1] - 800 / 600) < 0.01


def test_heic_roundtrip_when_available():
    pytest.importorskip("pillow_heif")
    b = io.BytesIO()
    Image.new("RGB", (240, 160), (30, 120, 60)).save(b, "HEIF", exif=make_exif(gps=GPS_AIZU, f35=24).tobytes())
    p = load_image(b.getvalue())
    assert p.size == (240, 160) and p.meta.values.get("lat") == pytest.approx(37.487700, abs=1e-5)


@pytest.mark.parametrize("w,h", [(4032, 3024), (6000, 4000), (1920, 1080), (3024, 4032), (1000, 1000)])
def test_intrinsics_from_35mm_for_other_aspects_and_sizes(w, h):
    meta = PhotoMeta(values={"focal_length_35mm_mm": 26.0}, source={"focal_length_35mm_mm": "exif"})
    K, info, _ = estimate_intrinsics(meta, w, h)
    assert K.image_width == w and K.image_height == h
    assert math.hypot(w / K.fx, h / K.fy) == pytest.approx(math.hypot(36, 24) / 26.0)
    assert K.fx == pytest.approx(K.fy)


# ------------------------------------------------------------------ adjustment I/O
def test_adjustment_roundtrip(tmp_path):
    cam = Camera(Intrinsics(4032, 3024, 3000, 3010, 2000, 1500), Attitude(12.5, -1.2, 0.7), BrownConrady(-0.05, 0.01, 0.001, 0.0))
    d = adjustment_dict("p1", (37.4877, 139.9299), cam, observer_ground_m=221.0, camera_height_m=1.5, provenance={"yaw": {"source": "user"}})
    path = save_adjustment(tmp_path / "x" / "adj.json", d)
    d2, cam2 = load_adjustment(path)
    assert cam2.to_dict() == cam.to_dict() and d2["observer"]["lat"] == 37.4877 and d2["method"] == "manual"
    bad = json.loads(path.read_text()); bad["schema_version"] = 999
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        load_adjustment(path)


# ------------------------------------------------------------------ synthetic photo & error diagnosis
def toy_terrain():
    az = np.arange(0, 360, 0.1)
    el = 2.0 + 1.5 * np.sin(np.radians(az * 3)) + np.where((az > 28) & (az < 34), 4, 0)
    return az, np.stack([el - 1.0, el - 0.4, el]), el


def test_synthetic_photo_matches_its_truth_skyline():
    az, band, el = toy_terrain()
    cam = Camera(Intrinsics.from_hfov(800, 600, 60), Attitude(30, 3, 2))
    img, truth = render_synthetic_photo(cam, az, band, el, noise_sigma=0, blur_px=0, haze=0.0)
    arr = np.asarray(img, dtype=float)
    tv = truth["skyline_v"]
    # sky is blue-dominant, terrain is darker: find the first strongly 'non-sky' pixel per column and compare with truth
    err = []
    for x in range(20, 780, 20):
        col = arr[:, x, :]
        nonsky = np.where(col[:, 2] - col[:, 0] < 60)[0]          # terrain colours are not strongly blue
        nonsky = nonsky[nonsky > 5]
        if nonsky.size and np.isfinite(tv[x]):
            err.append(nonsky[0] - tv[x])
    assert len(err) > 20 and np.median(np.abs(err)) < 2.5


def test_true_camera_gives_zero_error_and_wrong_camera_does_not():
    az, band, el = toy_terrain()
    cam = Camera(Intrinsics.from_hfov(800, 600, 60), Attitude(30, 3, 2))
    _, truth = render_synthetic_photo(cam, az, band, el)
    m = skyline_errors(cam, az, el, truth["skyline_v"])
    assert m["px"]["max"] < 1e-9 and m["coverage"] == 1.0
    m2 = skyline_errors(cam.with_attitude(pitch_deg=5.0), az, el, truth["skyline_v"])    # 2 deg pitch error ~ 2 deg * fx*pi/180
    assert m2["px"]["mae"] == pytest.approx(2.0 * cam.intrinsics.fx * math.pi / 180, rel=0.05)


def test_residual_decomposition_recovers_known_terms():
    x = np.arange(1000.0)
    t = (x - 499.5) / 1000
    e = 12.0 + 40.0 * t + 25.0 * t * t + np.random.default_rng(0).normal(0, 0.5, 1000)
    d = decompose_residual(e)
    assert d["offset_px"] == pytest.approx(12.0, abs=0.3) and d["tilt_px_per_width"] == pytest.approx(40.0, abs=1.5)
    assert d["curvature_px"] == pytest.approx(25.0, abs=5) and d["rms_remaining"] < 1.0
    assert decompose_residual(np.full(1000, np.nan)).get("n") == 0


# ------------------------------------------------------------------ overlay
def test_overlay_renders_and_places_non_overlapping_labels():
    az, band, el = toy_terrain()
    cam = Camera(Intrinsics.from_hfov(1200, 900, 60), Attitude(31, 3, 0))
    peaks = [dict(azimuth_deg=31 + dx, elevation_deg=4.0 + 0.3 * i, status="visible", name_ja=f"山{i}", elevation_m=1000 + 50 * i, distance_m=15000 + 100 * i)
             for i, dx in enumerate(np.linspace(-24, 24, 12))]
    peaks.append(dict(azimuth_deg=210, elevation_deg=4, status="visible", name_ja="後方", elevation_m=2000, distance_m=1000))   # behind the camera
    peaks.append(dict(azimuth_deg=31, elevation_deg=5, status="occluded", name_ja="遮蔽", elevation_m=2000, distance_m=1000))   # hidden
    fig, info = render_overlay(None, cam, az, el, peaks, layers=(az, band), max_px=900, return_info=True)
    names = [p["name_ja"] for p in info["labels_placed"]]
    assert "後方" not in names and "遮蔽" not in names and len(names) >= 5
    boxes = [p["box_px"] for p in info["labels_placed"]]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            assert a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1], "labels overlap"
    assert figure_to_array(fig).shape[:2] == (675, 900)


def test_overlay_photo_aspect_mismatch_rejected():
    az, band, el = toy_terrain()
    cam = Camera(Intrinsics.from_hfov(1200, 900, 60), Attitude(31, 3, 0))
    with pytest.raises(ValueError):
        render_overlay(np.zeros((300, 900, 3), dtype=np.uint8), cam, az, el, [])
    render_overlay(np.zeros((450, 600, 3), dtype=np.uint8), cam, az, el, [])      # down-scaled preview of the same aspect is fine


# ------------------------------------------------------------------ portrait photos and EXIF orientation (real-photo failure investigation)
def test_portrait_phone_photo_with_exif_orientation_6_gets_the_right_intrinsics():
    """A phone stores 4032x3024 pixels and tags Orientation=6 (rotate 90 deg clockwise to display). The upright image is 3024x4032."""
    ex = make_exif(orientation=6, gps=GPS_AIZU, f35=26)
    p = load_image(jpeg_bytes(w=403, h=302, exif=ex))                     # stored landscape, displayed portrait
    assert p.stored_size == (403, 302) and p.size == (302, 403) and p.orientation_applied == 6
    K, info, _ = estimate_intrinsics(p.meta, *p.size)
    assert (K.image_width, K.image_height) == (302, 403)
    assert K.focal_35mm_equiv() == pytest.approx(26.0)
    assert K.hfov_deg < K.vfov_deg                                        # portrait: narrow horizontally, wide vertically
    # the SAME lens held landscape sees the same two angles swapped, and fx is identical (square pixels, diagonal convention)
    Kl, _, _ = estimate_intrinsics(p.meta, 403, 302)
    assert Kl.fx == pytest.approx(K.fx) and Kl.hfov_deg == pytest.approx(K.vfov_deg, abs=1e-9) and Kl.vfov_deg == pytest.approx(K.hfov_deg, abs=1e-9)


def test_downscaled_portrait_photo_keeps_the_field_of_view():
    ex = make_exif(orientation=6, gps=GPS_AIZU, f35=26)
    full = load_image(jpeg_bytes(w=800, h=600, exif=ex))
    small = load_image(jpeg_bytes(w=800, h=600, exif=ex), max_pixels=100_000)
    Kf, _, _ = estimate_intrinsics(full.meta, *full.size); Ks, _, _ = estimate_intrinsics(small.meta, *small.size)
    assert Ks.hfov_deg == pytest.approx(Kf.hfov_deg, abs=0.05) and Ks.vfov_deg == pytest.approx(Kf.vfov_deg, abs=0.05)     # integer pixel sizes change the aspect by ~0.1%
    assert Ks.fx < Kf.fx                                                  # fewer pixels, same angles
