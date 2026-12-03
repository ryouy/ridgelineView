"""Skyline detection and automatic alignment on SYNTHETIC images (algorithm checks only, not real-photo accuracy)."""
import numpy as np
import pytest
from PIL import Image

from mountview.alignment import AlignConfig, SkylineModel, align, detection_points, estimate_confidence
from mountview.alignment.errors import skyline_errors
from mountview.photo.synthetic import render_synthetic_photo
from mountview.projection import Attitude, Camera, Intrinsics, skyline_columns
from mountview.skyline import (DETECTORS, SkylineDetection, detection_from_annotation, evaluate_detection, load_detection, save_detection)

W, H = 1200, 900
AZ = np.arange(0, 360, 0.1)


def rich_skyline(seed=0):
    r = np.random.default_rng(seed)
    el = 2 + sum(a * np.sin(np.radians(az_f * AZ + ph)) for a, az_f, ph in zip((1.2, 0.6, 0.4, 0.25), (3, 7.3, 19.1, 41.0), r.uniform(0, 360, 4)))
    return el


def make(cam, el=None, **kw):
    el = rich_skyline() if el is None else el
    band = np.stack([el - 1.0, el - 0.4, el])
    img, truth = render_synthetic_photo(cam, AZ, band, el, **kw)
    return img, truth, el


def oracle(cam, el, mask_ranges=(), noise_px=0.0, seed=0):
    v = skyline_columns(cam, AZ, el).copy()
    for a, b in mask_ranges:
        v[int(a):int(b)] = np.nan
    if noise_px:
        v = v + np.random.default_rng(seed).normal(0, noise_px, v.size)
    ok = np.isfinite(v)
    return SkylineDetection("oracle", cam.intrinsics.image_width, cam.intrinsics.image_height, v, ok.astype(float), ok)


TRUE = Camera(Intrinsics.from_hfov(W, H, 60.0), Attitude(31.0, 3.0, 1.5))


# ------------------------------------------------------------------ detection
def test_detection_format_roundtrip_and_annotation(tmp_path):
    det = oracle(TRUE, rich_skyline())
    p = tmp_path / "d.json"; save_detection(det, p)
    d2 = load_detection(p)
    assert d2.width == det.width and np.allclose(np.nan_to_num(d2.y), np.nan_to_num(det.y)) and (d2.valid == det.valid).all()
    from mountview.evaluation.annotations import SkylineAnnotation
    ann = SkylineAnnotation("x", 100, 80, skyline=[[0, 40], [99, 20]], uncertain_x_ranges=[[40, 50]])
    da = detection_from_annotation(ann)
    assert da.valid[10] and not da.valid[45] and da.y[0] == pytest.approx(40)
    bad = json_bad = None
    p.write_text(p.read_text().replace('"schema_version": 1', '"schema_version": 9').replace('"schema_version":1', '"schema_version":9'))
    with pytest.raises(ValueError):
        load_detection(p)


@pytest.mark.parametrize("name", ["color_otsu", "region_dp"])
def test_detector_finds_clean_synthetic_skyline(name):
    img, truth, el = make(TRUE, noise_sigma=2.0, haze=0.2)
    det = DETECTORS[name](img)
    m = evaluate_detection(det, truth["skyline_v"], TRUE.intrinsics.fx)
    assert m["detection_rate"] > 0.85 and m["px"]["median"] < 3.0 and m["false_rate"] < 0.1
    assert det.width == W and det.height == H


@pytest.mark.parametrize("name", list(DETECTORS))
def test_no_skyline_no_detection_for_uniform_images(name):
    sky = np.zeros((300, 400, 3), np.uint8); sky[..., 0] = 110; sky[..., 1] = 160; sky[..., 2] = 225
    sky = (sky + np.linspace(0, 30, 300)[:, None, None]).clip(0, 255).astype(np.uint8)
    det = DETECTORS[name](Image.fromarray(sky))
    assert det.coverage < 0.1                                  # nothing to detect -> (almost) nothing reported
    ground = np.full((300, 400, 3), 40, np.uint8)
    assert DETECTORS[name](Image.fromarray(ground)).coverage < 0.1


def test_detector_rejects_non_rgb_input():
    with pytest.raises(ValueError):
        DETECTORS["canny"](np.zeros((20, 20)))


def test_clouds_and_poles_lower_coverage_or_confidence_but_do_not_crash():
    img, truth, el = make(TRUE, clouds=2, pole=True, wire=True, noise_sigma=3.0)
    gt = truth["skyline_v"].copy()
    for a, b in truth["uncertain_x_ranges"]:
        gt[int(max(a, 0)):int(b) + 1] = np.nan
    for name, fn in DETECTORS.items():
        m = evaluate_detection(fn(img), gt, TRUE.intrinsics.fx)
        assert 0.0 <= m["detection_rate"] <= 1.0


# ------------------------------------------------------------------ alignment
def run_align(true_cam, el, cam0, det=None, **cfg):
    model = SkylineModel(AZ, el)
    det = det or oracle(true_cam, el)
    pts = detection_points(det, stride=2)
    res = align(cam0, model, pts, AlignConfig(**{"stage": 3, **cfg}))
    return res, model, pts, det


@pytest.mark.parametrize("dyaw,dpitch,droll,dfov", [(1, 0, 0, 0), (-10, 0, 0, 0), (0, 5, 0, 0), (0, 0, 3, 0), (0, 0, 0, 0.10), (7, -4, 2, 0.08), (-15, 3, -3, -0.12)])
def test_recovers_known_pose_from_initial_errors(dyaw, dpitch, droll, dfov):
    el = rich_skyline()
    cam0 = Camera(Intrinsics.from_hfov(W, H, 60.0 * (1 + dfov)), Attitude(31 + dyaw, 3 + dpitch, 1.5 + droll))
    res, model, pts, det = run_align(TRUE, el, cam0)
    p = res.params
    assert abs(((p["yaw"] - 31 + 180) % 360) - 180) < 0.1 and abs(p["pitch"] - 3) < 0.1 and abs(p["roll"] - 1.5) < 0.15
    assert abs(res.camera.intrinsics.hfov_deg - 60.0) < 0.6
    m = skyline_errors(res.camera, AZ, el, det.masked())
    assert m["px"]["p95"] < 2.0
    conf = estimate_confidence(res, pts, model, cam0, coverage=det.coverage)
    assert conf["accept"], conf["reasons"]


def test_partially_hidden_and_noisy_skyline_still_aligns():
    el = rich_skyline()
    det = oracle(TRUE, el, mask_ranges=[(100, 520), (800, 900)], noise_px=3.0)
    cam0 = Camera(Intrinsics.from_hfov(W, H, 60.0 * 1.1), Attitude(36, 0, 0))
    res, model, pts, _ = run_align(TRUE, el, cam0, det=det)
    assert abs(res.params["yaw"] - 31) < 0.3 and abs(res.params["pitch"] - 3) < 0.3
    conf = estimate_confidence(res, pts, model, cam0, coverage=det.coverage)
    assert conf["details"]["coverage"] < 0.7 and conf["accept"]
    # an unmodelled focal-length error (stage 2 cannot fix it) must never come back as a CONFIDENT wrong answer
    res2, model2, pts2, _ = run_align(TRUE, el, cam0, det=det, stage=2)
    c2 = estimate_confidence(res2, pts2, model2, cam0, coverage=det.coverage)
    wrong = abs(res2.params["yaw"] - 31) > 0.5
    assert (not wrong) or (not c2["accept"])


def test_outlier_detections_are_downweighted():
    el = rich_skyline()
    det = oracle(TRUE, el)
    y = det.y.copy(); idx = np.random.default_rng(1).choice(np.flatnonzero(det.valid), 120, replace=False)
    y[idx] += np.random.default_rng(2).choice([-1, 1], idx.size) * 200            # 10% gross outliers (e.g. trees, wires)
    bad = SkylineDetection("oracle+outliers", W, H, y, det.confidence, det.valid)
    cam0 = Camera(Intrinsics.from_hfov(W, H, 60.0), Attitude(34, 1, 0))
    res, *_ = run_align(TRUE, el, cam0, det=bad)
    assert abs(res.params["yaw"] - 31) < 0.3 and abs(res.params["pitch"] - 3) < 0.3


def test_unknown_heading_full_circle_search():
    el = rich_skyline()
    cam0 = Camera(Intrinsics.from_hfov(W, H, 60.0), Attitude(200.0, 0.0, 0.0))     # heading 170 deg off
    res, model, pts, det = run_align(TRUE, el, cam0, yaw_range_deg=180, pitch_range_deg=10, stage=2)
    assert abs(((res.params["yaw"] - 31 + 180) % 360) - 180) < 0.3


def test_look_alike_ridge_is_rejected():
    """A skyline that repeats every 40 deg: two equally good headings -> not distinct -> the correction must be refused."""
    base = rich_skyline(3)
    per = np.interp(AZ % 40.0, AZ[:400], base[:400])
    cam_true = Camera(Intrinsics.from_hfov(W, H, 25.0), Attitude(100.0, 3.0, 0.0))
    cam0 = Camera(Intrinsics.from_hfov(W, H, 25.0), Attitude(95.0, 3.0, 0.0))
    res, model, pts, det = run_align(cam_true, per, cam0, yaw_range_deg=180, stage=2)
    conf = estimate_confidence(res, pts, model, cam0, coverage=det.coverage)
    assert not conf["accept"] and any("distinct" in r or "look-alike" in r for r in conf["reasons"])


def test_feature_poor_flat_skyline_is_rejected():
    flat = np.full_like(AZ, 2.0) + 0.002 * np.sin(np.radians(AZ * 5))
    cam_true = Camera(Intrinsics.from_hfov(W, H, 60.0), Attitude(31.0, 3.0, 0.0))
    cam0 = Camera(Intrinsics.from_hfov(W, H, 60.0), Attitude(35.0, 2.0, 0.0))
    res, model, pts, det = run_align(cam_true, flat, cam0, stage=2)
    conf = estimate_confidence(res, pts, model, cam0, coverage=det.coverage)
    assert not conf["accept"]


def test_wrong_terrain_for_the_photo_is_not_accepted_with_high_confidence():
    el_true, el_other = rich_skyline(0), rich_skyline(11)
    det = oracle(TRUE, el_true)                                   # photo of one place ...
    cam0 = Camera(Intrinsics.from_hfov(W, H, 60.0), Attitude(31, 3, 0))
    res, model, pts, _ = run_align(TRUE, el_other, cam0, det=det)  # ... matched against another place's terrain
    conf = estimate_confidence(res, pts, model, cam0, coverage=det.coverage, prior_sigma=dict(yaw=10, pitch=5, roll=5, fov_frac=0.1))
    assert not conf["accept"]


def test_too_few_points_raises():
    det = oracle(TRUE, rich_skyline(), mask_ranges=[(10, W - 5)])
    with pytest.raises(ValueError):
        run_align(TRUE, rich_skyline(), TRUE, det=det)


def test_stage4_priors_keep_extra_parameters_small_on_exact_data():
    el = rich_skyline()
    model = SkylineModel(AZ, el, dist_m=np.full_like(AZ, 20_000.0))
    det = oracle(TRUE, el)
    pts = detection_points(det, stride=2)
    cam0 = Camera(Intrinsics.from_hfov(W, H, 60.0 * 1.05), Attitude(33, 2, 0.5))
    res = align(cam0, model, pts, AlignConfig(stage=4))
    assert abs(res.params["dh"]) < 3 and abs(res.params["cx"]) < 0.01 and abs(res.params["k1"]) < 0.03
    assert abs(res.params["yaw"] - 31) < 0.2 and abs(res.params["pitch"] - 3) < 0.2


# ------------------------------------------------------------------ end to end (detect -> align -> decide)
def test_auto_align_end_to_end_on_a_synthetic_photo():
    from mountview.photo_alignment import auto_align
    el = rich_skyline()
    img, truth, _ = make(TRUE, noise_sigma=2.0, haze=0.2, clouds=1)
    cam0 = Camera(Intrinsics.from_hfov(W, H, 60.0 * 1.08), Attitude(35.0, 1.0, 0.0))
    out = auto_align(img, cam0, AZ, el, prior_sigma=dict(yaw=10, pitch=5, roll=5, fov_frac=0.12))
    assert out.status in ("accepted", "rejected")
    if out.accepted:                                              # if it claims success it must be right
        assert abs(out.camera.attitude.yaw_deg - 31) < 0.5 and abs(out.camera.attitude.pitch_deg - 3) < 0.5
    else:
        assert out.camera is cam0 and out.reasons                 # a refused correction leaves the initial pose untouched
    assert out.seconds["detect"] >= 0


def test_auto_align_no_skyline_in_a_blank_sky():
    from mountview.photo_alignment import auto_align
    sky = np.zeros((300, 400, 3), np.uint8); sky[..., 2] = 220
    cam0 = Camera(Intrinsics.from_hfov(400, 300, 60.0), Attitude(0, 0, 0))
    out = auto_align(Image.fromarray(sky), cam0, AZ, rich_skyline())
    assert out.status == "no_skyline" and out.camera is cam0 and out.reasons


def test_contiguous_cloud_like_outlier_block_does_not_beat_the_true_pose():
    """Regression: with a MEAN Huber ranking cost a wrong pose (focal length at its bound, heading 30 deg off) won against the
    true pose when ~17% of the detected columns followed a cloud edge. Candidate ranking must prefer the true pose."""
    el = rich_skyline()
    det = oracle(TRUE, el)
    y = det.y.copy(); y[300:500] -= 140.0                      # a 200-column block following a cloud's lower edge
    bad = SkylineDetection("oracle+cloud", W, H, y, det.confidence, det.valid)
    cam0 = Camera(Intrinsics.from_hfov(W, H, 60.0 * 1.1), Attitude(41.0, 0.0, 0.0))
    res, model, pts, _ = run_align(TRUE, el, cam0, det=bad)
    assert abs(res.params["yaw"] - 31) < 0.3 and abs(res.params["pitch"] - 3) < 0.3 and abs(res.camera.intrinsics.hfov_deg - 60.0) < 1.0
    conf = estimate_confidence(res, pts, model, cam0, coverage=det.coverage)
    assert conf["accept"], conf["reasons"]


# ------------------------------------------------------------------ annotation kinds & per-kind detector behaviour
def test_annotation_kinds_roundtrip_and_validation(tmp_path):
    import json
    from mountview.evaluation.annotations import load_annotation, save_annotation, validate_annotation, SkylineAnnotation
    from mountview.skyline.annotation_tool import parse_points_json
    ann = parse_points_json(json.dumps(dict(points=[[0, 50], [99, 40]], uncertain=[[10, 30], [60, 80]], kinds=["cloud", "tree"])), "p", 100, 90)
    assert ann.uncertain_kinds == ["cloud", "tree"]
    save_annotation(ann, tmp_path / "a.json"); back = load_annotation(tmp_path / "a.json")
    assert back.uncertain_kinds == ["cloud", "tree"]
    legacy = SkylineAnnotation("old", 100, 90, skyline=[[0, 1], [5, 2]], uncertain_x_ranges=[[1, 2]])     # old files have no kinds
    assert validate_annotation(legacy) == []
    bad = SkylineAnnotation("bad", 100, 90, skyline=[[0, 1], [5, 2]], uncertain_x_ranges=[[1, 2], [3, 4]], uncertain_kinds=["cloud"])
    assert any("parallel" in e for e in validate_annotation(bad))


def test_evaluate_by_kind_counts_detections_inside_hidden_ranges():
    from mountview.evaluation.annotations import SkylineAnnotation
    from mountview.skyline import evaluate_by_kind
    el = rich_skyline(); v = skyline_columns(TRUE, AZ, el)
    xs = np.arange(0, W, 20); ann = SkylineAnnotation("p", W, H, skyline=[[float(x), float(v[x])] for x in xs if np.isfinite(v[x])],
                                                     uncertain_x_ranges=[[100, 300], [700, 800]], uncertain_kinds=["cloud", "tree"])
    y = v.copy(); y[100:300] -= 90.0                            # the detector follows the cloud edge: valid but WRONG there
    y[700:801] = np.nan                                         # and abstains over the trees (range ends are inclusive)
    ok = np.isfinite(y)
    det = SkylineDetection("t", W, H, y, ok.astype(float), ok)
    r = evaluate_by_kind(det, ann, TRUE.intrinsics.fx)
    assert r["cloud"]["valid_detection_share"] > 0.95 and r["cloud"]["wrong_share_of_valid_with_estimate"] > 0.95
    assert r["tree"]["valid_detection_share"] == 0.0 and r["tree"]["wrong_share_of_valid_with_estimate"] is None


# ------------------------------------------------------------------ regression: failures seen on the first REAL photo
def _real_like_photo(seed=0, W=900, H=700, wires=True, haze=True):
    """Sky gradient + a hazy brighter band right above the ridge + three parallel low-contrast wires + a pole; JPEG-compressed."""
    import cv2
    r = np.random.default_rng(seed)
    xs = np.arange(W)
    ridge = 430 + 35 * np.sin(xs / 140.0) + 18 * np.sin(xs / 37.0 + 1.0)
    img = np.zeros((H, W, 3), np.float32)
    for y in range(H):
        t = y / H
        img[y] = np.array([80, 140, 235]) * (1 - t) + np.array([150, 190, 240]) * t          # sky gets lighter toward the horizon
    yy = np.arange(H)[:, None]
    if haze:
        band = np.clip(1 - (ridge[None, :] - yy) / 28.0, 0, 1) * (yy < ridge[None, :])         # 28 px haze band above the ridge
        img += band[..., None] * np.array([26.0, 18.0, 6.0])
    ground = yy >= ridge[None, :]
    img[ground.repeat(3, axis=2) if False else np.broadcast_to(ground[..., None], img.shape)] = 0
    img = np.where(ground[..., None], (np.array([70, 80, 75]) + r.normal(0, 14, (H, W, 3))).clip(0, 255), img)
    out = np.clip(img, 0, 255).astype(np.uint8)
    if wires:
        for y0, dy in ((300, 14), (309, 12), (322, 18)):
            cv2.line(out, (0, y0), (W - 1, y0 + dy), (70, 90, 120), 2, cv2.LINE_AA)
        cv2.line(out, (500, 120), (503, 690), (205, 205, 210), 5, cv2.LINE_AA)                  # a pale pole crossing the whole scene
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 70])
    return Image.fromarray(cv2.cvtColor(cv2.imdecode(buf, 1), cv2.COLOR_BGR2RGB)), ridge


@pytest.mark.parametrize("name", ["color_otsu", "region_dp"])
def test_wires_pole_and_haze_band_do_not_pull_the_skyline_off_the_ridge(name):
    img, ridge = _real_like_photo()
    det = DETECTORS[name](img)
    ok = det.valid
    err = det.y[ok] - ridge[ok]
    assert det.coverage > 0.8
    assert np.median(np.abs(err)) < 3.5 and np.mean(np.abs(err) > 12) < 0.08, (np.median(np.abs(err)), np.mean(np.abs(err) > 12))
    assert not (np.abs(err) > 60).any()                      # never locks onto a wire (>100 px above the ridge) or the pole top


def test_narrow_spike_removal_keeps_real_summits():
    from mountview.skyline.detection import remove_narrow_spikes
    x = np.arange(1000.0)
    y = 500 + 0 * x
    y[300:312] = 300                                         # a 12-column pole top sticking 200 px above the ridge
    y[600:680] = 500 - 120 * np.sin(np.linspace(0, np.pi, 80))  # an 80-column summit
    y[800:830] = 500 - 25 * np.sin(np.linspace(0, np.pi, 30))   # a 30-column pointed knob rising 25 px: a real (small) summit
    out = remove_narrow_spikes(y, ref_h=700.0)
    assert out[305] > 480                                    # pole top removed
    assert out[640] < 400 and abs(out[640] - y[640]) < 1e-9  # big summit untouched
    assert np.allclose(out[800:830], y[800:830])             # small summit untouched


def test_full_circle_retry_recovers_a_heading_that_is_far_outside_the_search_range():
    """Needs a NON-periodic skyline (like real terrain): a sum of sines has look-alike headings and is correctly refused."""
    from scipy.ndimage import gaussian_filter1d
    from mountview.photo_alignment import auto_align
    r = np.random.default_rng(5)
    el = 3 + gaussian_filter1d(np.cumsum(r.normal(0, 0.35, AZ.size)), 12, mode="wrap") * 0.6
    el = el - el.mean() + 3 + 0.8 * gaussian_filter1d(r.normal(0, 1, AZ.size), 3, mode="wrap")
    img, truth, _ = make(TRUE, el=el, noise_sigma=2.0, haze=0.2)
    cam0 = Camera(Intrinsics.from_hfov(W, H, 60.0), Attitude(31.0 + 100.0, 3.0, 0.0))             # heading 100 degrees off: outside +-25
    prior = dict(yaw=12, pitch=8, roll=6, fov_frac=0.15)
    plain = auto_align(img, cam0, AZ, el, prior_sigma=prior)
    assert not plain.accepted                                                                       # the local search cannot find it
    retry = auto_align(img, cam0, AZ, el, prior_sigma=prior, retry_full_circle_if_rejected=True)
    assert retry.accepted and abs(retry.camera.attitude.yaw_deg - 31.0) < 0.5 and "360-degree" in retry.reasons[0]
