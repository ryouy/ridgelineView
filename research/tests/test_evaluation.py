import json
import numpy as np
import pytest
from PIL import Image

from mountview.evaluation import (extract_exif, new_record_from_photo, save_record, load_record, split_by_location,
                                  PhotoRecord, SkylineAnnotation, PeakAnnotation, validate_annotation,
                                  save_annotation, load_annotation, skyline_to_columns, skyline_pixel_errors,
                                  peak_position_errors, recognition_prf, f_px_from_fov, pixel_to_angle_deg)


def make_jpeg(path, with_gps=True):
    im = Image.new("RGB", (400, 300), "white")
    ex = Image.Exif()
    ex[0x0110] = "iPhone 15 Pro"                      # Model
    ex[0x0112] = 1
    sub = {0x920A: 6.765, 0xA405: 24, 0x9003: "2026:11:30 10:00:00", 0xA434: "iPhone 15 Pro back camera"}
    ex.get_ifd(0x8769).update(sub)
    if with_gps:
        ex.get_ifd(0x8825).update({1: "N", 2: (37.0, 29.0, 15.0), 3: "E", 4: (139.0, 55.0, 48.0), 5: 0, 6: 212.5,
                                   16: "T", 17: 45.5})
    im.save(path, exif=ex)


def test_extract_exif_values(tmp_path):
    p = tmp_path / "a.jpg"; make_jpeg(p)
    d = extract_exif(p)
    assert d["lat"] == pytest.approx(37 + 29 / 60 + 15 / 3600) and d["lon"] == pytest.approx(139 + 55 / 60 + 48 / 3600)
    assert d["observer_altitude_m"] == pytest.approx(212.5) and d["heading_deg"] == pytest.approx(45.5) and d["heading_ref"] == "true"
    assert d["focal_length_mm"] == pytest.approx(6.765) and d["focal_length_35mm_mm"] == 24
    assert d["image_width_px"] == 400 and d["device_model"] == "iPhone 15 Pro" and d["lens"].startswith("iPhone")


def test_missing_exif_is_none_not_guessed(tmp_path):
    p = tmp_path / "b.jpg"; Image.new("RGB", (10, 10)).save(p)
    d = extract_exif(p)
    assert d["lat"] is None and d["focal_length_mm"] is None and d["heading_deg"] is None and d["image_width_px"] == 10


def test_record_roundtrip_and_manual_override(tmp_path):
    p = tmp_path / "a.jpg"; make_jpeg(p)
    r = new_record_from_photo(p, location_id="aizu-01", camera_height_m=1.5, weather="clear")
    save_record(r, tmp_path / "r.json"); r2 = load_record(tmp_path / "r.json")
    assert r2.location_id == "aizu-01" and r2.camera_height_m == 1.5 and r2.lat == pytest.approx(r.lat)
    with pytest.raises(KeyError):
        new_record_from_photo(p, bogus=1)


def test_split_by_location_never_splits_a_location():
    recs = [PhotoRecord(photo_id=f"p{i}", location_id=f"L{i // 4}") for i in range(20)]
    s = split_by_location(recs, 0.4, seed=1)
    for loc in {r.location_id for r in recs}:
        assert len({s[r.photo_id] for r in recs if r.location_id == loc}) == 1
    assert set(s.values()) == {"dev", "test"}


def test_annotation_validation_and_columns(tmp_path):
    a = SkylineAnnotation("p1", 100, 50, skyline=[[0, 30], [50, 10], [99, 20]], uncertain_x_ranges=[[60, 70]],
                          peaks=[PeakAnnotation("X岳", 50, 10)])
    assert validate_annotation(a) == []
    y = skyline_to_columns(a)
    assert y[50] == pytest.approx(10) and np.isnan(y[65]) and y.size == 100
    save_annotation(a, tmp_path / "a.json"); b = load_annotation(tmp_path / "a.json")
    assert b.peaks[0].name_ja == "X岳"
    bad = SkylineAnnotation("p", 100, 50, skyline=[[10, 5], [5, 6]], peaks=[PeakAnnotation("Y", 200, 5, visibility="??")])
    assert len(validate_annotation(bad)) >= 3
    with pytest.raises(ValueError):
        save_annotation(bad, tmp_path / "bad.json")


def test_skyline_error_pixels_and_angles():
    f = f_px_from_fov(1000, 60)
    gt = np.full(1000, 200.0); pred = gt + 5.0
    r = skyline_pixel_errors(pred, gt, f)
    assert r["px"]["mae"] == 5 and r["px"]["bias"] == 5
    assert r["deg"]["mae"] == pytest.approx(np.degrees(np.arctan(5 / f)))
    pred[:10] = np.nan
    assert skyline_pixel_errors(pred, gt, f)["px"]["n"] == 990


def test_f_px_from_fov_known_value():
    assert f_px_from_fov(1000, 90) == pytest.approx(500.0)
    assert pixel_to_angle_deg(500, 500) == pytest.approx(45.0)


def test_peak_errors_and_unmatched():
    r = peak_position_errors({"A": (10, 10), "B": (50, 50), "C": (0, 0)}, {"A": (13, 14), "B": (50, 50), "D": (1, 1)}, 800)
    assert r["dist_px"]["max"] == pytest.approx(5.0) and r["missing_in_pred"] == ["D"] and r["extra_in_pred"] == ["C"]


def test_recognition_prf():
    r = recognition_prf(["A", "B", "C"], ["A", "B", "D"], hidden_but_predicted=["C"])
    assert r["tp"] == 2 and r["fp"] == 1 and r["fn"] == 1
    assert r["precision"] == pytest.approx(2 / 3) and r["recall"] == pytest.approx(2 / 3) and r["hidden_shown_rate"] == pytest.approx(1 / 3)
