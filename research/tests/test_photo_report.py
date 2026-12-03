import json

import numpy as np
import pytest
from PIL import Image

from mountview.evaluation.annotations import SkylineAnnotation
from mountview.evaluation.photo_report import build_photo_report, camera_params, errors_vs_annotation, image_digest, save_report, summary_row
from mountview.photo_alignment import auto_align
from mountview.projection import Attitude, Camera, Intrinsics, skyline_columns
from mountview.skyline import SkylineDetection

AZ = np.arange(0, 360, 0.1)
r = np.random.default_rng(0)
EL = 2 + sum(a * np.sin(np.radians(f * AZ + ph)) for a, f, ph in zip((1.2, .6, .4, .25), (3, 7.3, 19.1, 41.0), r.uniform(0, 360, 4)))
TRUE = Camera(Intrinsics.from_hfov(1200, 900, 60.0), Attitude(31.0, 3.0, 1.0))


def _alignment():
    v = skyline_columns(TRUE, AZ, EL); ok = np.isfinite(v)
    det = SkylineDetection("oracle", 1200, 900, v, ok.astype(float), ok)
    cam0 = Camera(Intrinsics.from_hfov(1200, 900, 66.0), Attitude(35.0, 0.0, 0.0))
    return auto_align(None, cam0, AZ, EL, detection=det, stage=3), cam0


def test_report_without_ground_truth_says_accuracy_is_unknown(tmp_path):
    al, cam0 = _alignment()
    img = Image.new("RGB", (1200, 900), (10, 20, 30))
    rep = build_photo_report(photo_id="p1", image=img, exif_values=dict(lat=37.1, lon=139.9, focal_length_35mm_mm=26.0), exif_sources=dict(lat="exif", lon="exif", focal_length_35mm_mm="exif"),
                             user_specified=dict(camera_height_m=1.5), estimated_info=[("fov", "63 deg", "estimated from 35mm")], cam_initial=cam0, alignment=al, observer=(37.1, 139.9), observer_source="exif")
    assert rep["accuracy"]["ground_truth_available"] is False and "UNKNOWN" in rep["accuracy"]["note"] and "NOT recognition accuracy" in rep["matching"]["note"]
    assert rep["decision"]["accepted"] and rep["parameters"]["applied_automatic"] is not None and rep["parameters"]["manual_final"] is None
    assert rep["exif"]["sources"]["lat"] == "exif" and rep["user_specified"]["camera_height_m"] == 1.5
    assert rep["detection"]["detection_rate"] > 0.9 and rep["matching"]["n_points"] > 100 and 0 < rep["confidence"]["overall"] <= 1
    path = save_report(rep, tmp_path / "a" / "report.json")
    assert json.loads(path.read_text())["photo"]["photo_id"] == "p1" and "pixels are not stored" in path.read_text()
    row = summary_row(rep)
    assert row["ground_truth"] is False and row["accepted"] is True and row["yaw_opt"] == pytest.approx(31.0, abs=0.3)


def test_rejected_alignment_leaves_applied_parameters_empty():
    al, cam0 = _alignment()
    al.status = "rejected"; al.reasons = ["demo reason"]
    rep = build_photo_report(photo_id="p2", image=Image.new("RGB", (4, 4)), exif_values={}, exif_sources={}, user_specified={}, estimated_info=[], cam_initial=cam0, alignment=al)
    assert rep["parameters"]["applied_automatic"] is None and rep["parameters"]["optimiser_result"] is not None and rep["decision"]["reasons"] == ["demo reason"]


def test_errors_vs_human_annotation_scores_each_camera_and_skips_excluded_columns():
    v = skyline_columns(TRUE, AZ, EL)
    xs = np.arange(0, 1200, 30)
    ann = SkylineAnnotation("p", 1200, 900, skyline=[[float(x), float(v[x])] for x in xs if np.isfinite(v[x])], uncertain_x_ranges=[[300, 600]])
    wrong = Camera(TRUE.intrinsics, Attitude(31.0, 6.0, 1.0))      # 3 deg pitch error ~ 54 px at f=1039
    e = errors_vs_annotation(dict(truth=TRUE, wrong=wrong, none=None), AZ, EL, ann)
    assert set(e) == {"truth", "wrong"} and e["truth"]["px"]["p95"] < 3.0 and e["wrong"]["px"]["median"] > 30
    assert e["truth"]["n_evaluated"] < 1200 - 300 + 5                          # the uncertain range is not scored


def test_digest_is_stable_and_camera_params_roundtrip():
    a = Image.new("RGB", (8, 8), (1, 2, 3)); b = Image.new("RGB", (8, 8), (1, 2, 4))
    assert image_digest(a) == image_digest(a.copy()) and image_digest(a) != image_digest(b)
    p = camera_params(TRUE)
    assert p["yaw_deg"] == pytest.approx(31.0) and p["hfov_deg"] == pytest.approx(60.0) and p["distortion"] is None and camera_params(None) is None
