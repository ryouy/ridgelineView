"""Camera projection tests. OpenCV is used only as an independent reference implementation."""
import math

import cv2
import numpy as np
import pytest

from mountview.projection import (Attitude, BrownConrady, Camera, Intrinsics, KannalaBrandt, attitude_from_matrix,
                                  direction_enu, horizon_line, matrix_from_quat, pixel_to_az_el, project_az_el,
                                  project_skyline, project_vectors, quat_from_matrix, rotation_enu_to_cam,
                                  skyline_columns, unproject_pixels, view_azimuth_range)

W, H = 4000, 3000


def cam(yaw=30.0, pitch=0.0, roll=0.0, hfov=66.0, w=W, h=H, dist=None):
    return Camera(Intrinsics.from_hfov(w, h, hfov), Attitude(yaw, pitch, roll), dist)


# ------------------------------------------------------------------ basic geometry
def test_forward_point_hits_principal_point():
    c = cam(30, 5)
    u, v, z, ok = project_az_el(c, 30, 5)
    assert ok and abs(u - c.intrinsics.cx) < 1e-9 and abs(v - c.intrinsics.cy) < 1e-9 and z > 0


def test_left_right_up_down_directions():
    c = cam(30, 5)
    u0, v0 = c.intrinsics.cx, c.intrinsics.cy
    assert project_az_el(c, 35, 5)[0] > u0          # clockwise azimuth -> right
    assert project_az_el(c, 25, 5)[0] < u0
    assert project_az_el(c, 30, 10)[1] < v0         # higher elevation -> up (smaller v)
    assert project_az_el(c, 30, 0)[1] > v0


def test_pinhole_closed_form():
    c = cam(0, 0, hfov=60)
    f = c.intrinsics.fx
    u, v, *_ = project_az_el(c, 10, 0)              # horizontal offset: x/z = tan(10 deg) (el = 0)
    assert u - c.intrinsics.cx == pytest.approx(f * math.tan(math.radians(10)), rel=1e-12)
    u, v, *_ = project_az_el(c, 0, 8)
    assert c.intrinsics.cy - v == pytest.approx(f * math.tan(math.radians(8)), rel=1e-12)


def test_hfov_vfov_consistency():
    K = Intrinsics.from_hfov(W, H, 66)
    assert K.hfov_deg == pytest.approx(66, abs=1e-9)
    c = Camera(K, Attitude(0, 0, 0))
    # the image edges are at +-hfov/2 -> pixel -0.5 and W-0.5
    u, *_ = project_az_el(c, 33, 0)
    assert u == pytest.approx(W - 0.5, abs=1e-6)
    assert K.vfov_deg == pytest.approx(math.degrees(2 * math.atan(math.tan(math.radians(33)) * H / W)), abs=1e-9)


def test_yaw_wraparound_continuity():
    a, b = cam(0, 3), cam(360, 3)
    assert np.allclose(a.R, b.R, atol=1e-12)
    # camera looking north: azimuths 359.5 and 0.5 are symmetric about the image centre
    c = cam(0, 0)
    u1 = project_az_el(c, 359.5, 0)[0]; u2 = project_az_el(c, 0.5, 0)[0]
    assert (u1 + u2) / 2 == pytest.approx(c.intrinsics.cx, abs=1e-6)
    # a skyline with a smooth ramp across 0/360 must give a continuous curve in the image
    az = np.arange(0, 360, 0.1)
    el = 2 + 0.05 * np.minimum(az, 360 - az)
    seg = project_skyline(c, az, el)["segments"]
    assert len(seg) == 1 and np.all(np.abs(np.diff(seg[0][1])) < 5)
    assert np.all(np.diff(seg[0][0]) > 0)


def test_pitch_moves_horizon_and_roll_rotates_it():
    f = cam().intrinsics.fx
    c = cam(0, 10)                                   # looking up 10 deg -> horizon lower in the image
    u, v, *_ = project_az_el(c, 0, 0)
    assert v - c.intrinsics.cy == pytest.approx(f * math.tan(math.radians(10)), rel=1e-12)
    c = cam(0, 0, roll=10)                           # positive roll lowers the right side: world on the right looks higher
    u_r, v_r, *_ = project_az_el(c, 10, 0)
    u_l, v_l, *_ = project_az_el(c, -10, 0)
    assert v_r < c.intrinsics.cy < v_l
    slope = math.degrees(math.atan2(v_r - v_l, u_r - u_l))
    assert slope == pytest.approx(-10, abs=0.2)      # horizon rises to the right by ~roll (small offsets, el=0 horizon)


def test_roll_is_rotation_about_the_principal_point():
    c0, c1 = cam(30, 4, 0), cam(30, 4, 17)
    az = np.array([22.0, 30.0, 37.0]); el = np.array([1.0, 4.0, 9.0])
    p0 = np.array(project_az_el(c0, az, el)[:2]) - np.array([[c0.intrinsics.cx], [c0.intrinsics.cy]])
    p1 = np.array(project_az_el(c1, az, el)[:2]) - np.array([[c1.intrinsics.cx], [c1.intrinsics.cy]])
    r = math.radians(17)
    # roll+ : camera right axis tilts down  =>  image points rotate counter-clockwise on screen (u, v with v down)
    Rm = np.array([[math.cos(r), math.sin(r)], [-math.sin(r), math.cos(r)]])
    assert np.allclose(Rm @ p0, p1, atol=1e-6)


def test_points_behind_camera_excluded():
    c = cam(0, 0)
    u, v, z, ok = project_az_el(c, [180.0, 0.0, 120.0], [0.0, 0.0, 0.0])
    assert list(ok) == [False, True, False]
    assert np.isnan(u[0]) and np.isnan(v[2])


def test_outside_image_clipping():
    c = cam(0, 0, hfov=40)
    _, _, _, ok_all = project_az_el(c, [0.0, 30.0], [0.0, 0.0])
    _, _, _, ok_clip = project_az_el(c, [0.0, 30.0], [0.0, 0.0], clip_to_image=True)
    assert list(ok_all) == [True, True] and list(ok_clip) == [True, False]


def test_zoom_and_crop():
    c = cam(0, 0, hfov=60)
    z = c.with_intrinsics(c.intrinsics.zoomed(2.0))
    u1 = project_az_el(c, 5, 0)[0] - c.intrinsics.cx
    u2 = project_az_el(z, 5, 0)[0] - z.intrinsics.cx
    assert u2 == pytest.approx(2 * u1, rel=1e-12)
    assert z.intrinsics.hfov_deg == pytest.approx(2 * math.degrees(math.atan(math.tan(math.radians(30)) / 2)), abs=1e-9)
    # crop keeps the focal length and shifts the principal point
    cr = c.with_intrinsics(c.intrinsics.cropped(500, 200, 2000, 1500))
    u_full, v_full, *_ = project_az_el(c, 10, 5)
    u_cr, v_cr, *_ = project_az_el(cr, 10, 5)
    assert (u_cr, v_cr) == pytest.approx((u_full - 500, v_full - 200), abs=1e-9)
    # resize keeps the FOV
    rs = c.with_intrinsics(c.intrinsics.resized(1000, 750))
    assert rs.intrinsics.hfov_deg == pytest.approx(60, abs=1e-9)
    u_rs = project_az_el(rs, 10, 5)[0]
    assert (u_rs + 0.5) == pytest.approx((u_full + 0.5) / 4, abs=1e-9)


def test_aspect_ratio_changes_vfov_not_hfov():
    a = Intrinsics.from_hfov(4000, 3000, 66); b = Intrinsics.from_hfov(4000, 2250, 66)
    assert a.hfov_deg == pytest.approx(b.hfov_deg) and b.vfov_deg < a.vfov_deg
    assert a.fx == pytest.approx(b.fx)


@pytest.mark.parametrize("clockwise", [True, False])
def test_rotated_portrait_equivalent_to_rotating_the_image(clockwise):
    c = cam(75, 6, 3, hfov=66)
    rp = c.intrinsics.rotated90(clockwise)
    c_rot = Camera(rp, Attitude(c.attitude.yaw_deg, c.attitude.pitch_deg, c.attitude.roll_deg + (-90 if clockwise else 90)))
    # test points projected through the rotated camera = old pixel coordinates rotated
    az = np.array([68.0, 75.0, 83.0, 71.0]); el = np.array([1.0, 6.0, 12.0, -2.0])
    u, v, *_ = project_az_el(c, az, el)
    u2, v2, *_ = project_az_el(c_rot, az, el)
    if clockwise:
        eu, ev = H - 1 - v, u
    else:
        eu, ev = v, W - 1 - u
    assert np.allclose(u2, eu, atol=1e-6) and np.allclose(v2, ev, atol=1e-6)


def test_35mm_equivalent_conventions():
    k = Intrinsics.from_focal_35mm(4032, 3024, 26.0, convention="diagonal")
    assert math.hypot(4032 / k.fx, 3024 / k.fy) == pytest.approx(math.hypot(36, 24) / 26.0, rel=1e-12)
    assert k.focal_35mm_equiv("diagonal") == pytest.approx(26.0, rel=1e-12)
    k2 = Intrinsics.from_focal_35mm(4032, 3024, 26.0, convention="long_side")
    assert k2.fx == pytest.approx(26.0 * 4032 / 36.0)
    assert k.fx != pytest.approx(k2.fx, rel=0.01)       # ~4% ambiguity for 4:3 is real and must stay visible
    # 3:2 images: both conventions coincide
    a = Intrinsics.from_focal_35mm(6000, 4000, 50, convention="diagonal"); b = Intrinsics.from_focal_35mm(6000, 4000, 50, convention="long_side")
    assert a.fx == pytest.approx(b.fx, rel=1e-9)
    with pytest.raises(ValueError):
        Intrinsics.from_focal_35mm(10, 10, 0)


def test_invalid_intrinsics_rejected():
    with pytest.raises(ValueError):
        Intrinsics(0, 10, 1, 1, 0, 0)
    with pytest.raises(ValueError):
        Intrinsics.from_hfov(100, 100, 180)


# ------------------------------------------------------------------ rotations
def test_attitude_roundtrip_and_quaternion():
    rng = np.random.default_rng(1)
    for _ in range(200):
        y, p, r = rng.uniform(0, 360), rng.uniform(-85, 85), rng.uniform(-180, 180)
        R = rotation_enu_to_cam(y, p, r)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12) and np.linalg.det(R) == pytest.approx(1.0)
        y2, p2, r2 = attitude_from_matrix(R)
        assert (y2 - y + 180) % 360 - 180 == pytest.approx(0, abs=1e-9)
        assert p2 == pytest.approx(p, abs=1e-9) and (r2 - r + 180) % 360 - 180 == pytest.approx(0, abs=1e-9)
        assert np.allclose(matrix_from_quat(quat_from_matrix(R)), R, atol=1e-12)


def test_optical_axis_is_forward_row():
    R = rotation_enu_to_cam(123, 17, 30)
    assert np.allclose(R[2], direction_enu(123, 17))
    assert np.allclose(R @ direction_enu(123, 17), [0, 0, 1])


def test_gimbal_lock_does_not_crash():
    y, p, r = attitude_from_matrix(rotation_enu_to_cam(40, 90, 0))
    assert p == pytest.approx(90) and r == 0.0


# ------------------------------------------------------------------ OpenCV agreement
def _random_dirs(n=300, seed=0):
    rng = np.random.default_rng(seed)
    az = rng.uniform(0, 360, n); el = rng.uniform(-30, 60, n)
    return az, el


def test_matches_opencv_pinhole():
    c = cam(200, 12, 7, hfov=70)
    az, el = _random_dirs()
    u, v, z, ok = project_az_el(c, az, el)
    X = direction_enu(az, el) * 1000.0
    rvec = cv2.Rodrigues(c.R)[0]
    pts, _ = cv2.projectPoints(X[ok], rvec, np.zeros(3), c.intrinsics.K, None)
    assert ok.sum() > 50
    assert np.allclose(pts.reshape(-1, 2), np.stack([u[ok], v[ok]], 1), atol=1e-6)


def test_matches_opencv_brown_conrady():
    d = BrownConrady(k1=-0.12, k2=0.03, p1=0.001, p2=-0.0008, k3=-0.004)
    c = cam(10, 3, -4, hfov=75, dist=d)
    az, el = _random_dirs(seed=2)
    u, v, z, ok = project_az_el(c, az, el)
    X = direction_enu(az, el)[ok] * 500.0
    pts, _ = cv2.projectPoints(X, cv2.Rodrigues(c.R)[0], np.zeros(3), c.intrinsics.K, d.cv_coeffs())
    assert np.allclose(pts.reshape(-1, 2), np.stack([u[ok], v[ok]], 1), atol=1e-6)


def test_matches_opencv_fisheye():
    d = KannalaBrandt(k1=0.02, k2=-0.01, k3=0.003, k4=-0.0005)
    c = cam(300, -5, 2, hfov=100, dist=d)
    az, el = _random_dirs(seed=3)
    u, v, z, ok = project_az_el(c, az, el)
    X = (direction_enu(az, el)[ok] * 200.0)
    Xc = (X @ c.R.T).reshape(-1, 1, 3)
    pts, _ = cv2.fisheye.projectPoints(Xc, np.zeros(3), np.zeros(3), c.intrinsics.K, d.cv_coeffs())
    assert np.allclose(pts.reshape(-1, 2), np.stack([u[ok], v[ok]], 1), atol=1e-6)


def test_undistort_matches_opencv_and_roundtrips():
    d = BrownConrady(k1=-0.15, k2=0.04, p1=0.002, p2=-0.001)
    rng = np.random.default_rng(5)
    x, y = rng.uniform(-0.6, 0.6, 400), rng.uniform(-0.45, 0.45, 400)
    xd, yd = d.distort(x, y)
    xu, yu = d.undistort(xd, yd)
    assert np.allclose(xu, x, atol=1e-9) and np.allclose(yu, y, atol=1e-9)
    ref = cv2.undistortPoints(np.stack([xd, yd], 1).reshape(-1, 1, 2), np.eye(3), d.cv_coeffs(), criteria=(3, 100, 1e-14)).reshape(-1, 2)
    assert np.allclose(ref[:, 0], x, atol=1e-6) and np.allclose(ref[:, 1], y, atol=1e-6)
    f = KannalaBrandt(0.02, -0.01, 0.003, -0.0005)
    xf, yf = f.distort(x * 2, y * 2)
    xb, yb = f.undistort(xf, yf)
    assert np.allclose(xb, x * 2, atol=1e-9) and np.allclose(yb, y * 2, atol=1e-9)


def test_zero_distortion_equals_pinhole():
    az, el = _random_dirs(seed=4)
    a = project_az_el(cam(50, 5, 3), az, el)
    b = project_az_el(cam(50, 5, 3, dist=BrownConrady()), az, el)
    c = project_az_el(cam(50, 5, 3, dist=KannalaBrandt()), az, el)
    ok = a[3]
    assert np.allclose(a[0][ok], b[0][ok]) and np.allclose(a[1][ok], b[1][ok])
    # fisheye with all-zero coefficients is the equidistant model, which differs from the pinhole away from the axis
    assert not np.allclose(a[0][ok], c[0][ok])


def test_unproject_roundtrip_with_distortion():
    d = BrownConrady(k1=-0.1, k2=0.02, p1=0.0005, p2=0.0003)
    c = cam(120, 8, 5, hfov=70, dist=d)
    az, el = np.array([100.0, 120.0, 140.0]), np.array([0.0, 8.0, 20.0])
    u, v, *_ = project_az_el(c, az, el)
    az2, el2 = pixel_to_az_el(c, u, v)
    assert np.allclose(az2, az, atol=1e-7) and np.allclose(el2, el, atol=1e-7)


# ------------------------------------------------------------------ skyline projection
def test_horizon_is_straight_at_zero_pitch_and_curved_when_pitched():
    c = cam(0, 0)
    h = horizon_line(c)
    us, vs = h["segments"][0]
    assert np.allclose(vs, c.intrinsics.cy, atol=1e-6)
    # a rectilinear lens maps straight lines to straight lines: the horizon stays straight for any pitch (roll = 0)
    c2 = cam(0, 15)
    us, vs = horizon_line(c2)["segments"][0]
    assert np.allclose(vs, c2.intrinsics.cy + c2.intrinsics.fx * math.tan(math.radians(15)), atol=1e-6)
    # ... and bends only through lens distortion (barrel: k1 < 0 pulls the far points toward the centre)
    c3 = cam(0, 15, dist=BrownConrady(k1=-0.2))
    us3, vs3 = horizon_line(c3)["segments"][0]
    assert vs3.max() - vs3.min() > 5.0


def test_skyline_columns_flat_and_ramp():
    c = cam(90, 0, hfov=40)
    az = np.arange(0, 360, 0.1)
    cols = skyline_columns(c, az, np.full_like(az, 3.0))
    assert np.isfinite(cols).all()                     # every column crossed
    # elevation el at azimuth offset a: v = cy - f * tan(el) / cos(a)
    a = np.arctan((np.arange(W) - c.intrinsics.cx) / c.intrinsics.fx)
    expect = c.intrinsics.cy - c.intrinsics.fx * np.tan(np.radians(3.0)) / np.cos(a)
    assert np.nanmax(np.abs(cols - expect)) < 1.0


def test_view_azimuth_range_and_zenith():
    c = cam(10, 0, hfov=60)
    a0, a1, pole = view_azimuth_range(c)
    assert not pole and a0 < 10 < a1 and (a1 - a0) == pytest.approx(60, abs=0.5)
    _, _, pole = view_azimuth_range(cam(10, 89, hfov=60))
    assert pole


def test_brown_model_does_not_fold_back():
    d = BrownConrady(k1=-0.2)
    lim = d.valid_radius()
    assert 1.0 < lim < 1.5                 # dr_d/dr = 1 + 3 k1 r^2 hits zero at r = 1.29
    c = cam(0, 0, hfov=120, dist=d)        # half-FOV 60 deg -> tan = 1.73 > limit: edge points must be dropped, not folded
    az = np.linspace(-60, 60, 241)
    u, v, z, ok = project_az_el(c, az, np.zeros_like(az))
    assert ok.any() and not ok.all()
    uu = u[ok]
    assert np.all(np.diff(uu) > 0)         # monotonic: no loops
    assert BrownConrady().valid_radius() == float("inf")
