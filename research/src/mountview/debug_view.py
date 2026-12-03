"""Debug information for photo/terrain alignment: everything that could explain a mismatch, in one place.

* ``debug_table``       : observer, height, DEM, attitude, field of view, focal length, resolution, intrinsics, provenance
* ``geometry_selfcheck``: sanity checks of the camera model (orientation, FOV relations, sign conventions, resize/crop/zoom)
* ``heading_report``    : EXIF heading and its reference (true / magnetic / unknown) and what it implies
* ``dem_bands_table``   : which DEM dataset/zoom/sampling step was used at which distance
Nothing here changes any result; it only reports.
"""
from __future__ import annotations

import math

import numpy as np

from .projection import Attitude, Camera, Intrinsics, az_el_from_enu, pixel_to_az_el, project_az_el


def camera_summary(cam: Camera) -> dict:
    K, a = cam.intrinsics, cam.attitude
    return dict(image=f"{K.image_width} x {K.image_height} px ({'portrait' if K.image_height > K.image_width else 'landscape'})",
                yaw_deg=a.yaw_deg % 360.0, pitch_deg=a.pitch_deg, roll_deg=a.roll_deg, hfov_deg=K.hfov_deg, vfov_deg=K.vfov_deg, dfov_deg=K.dfov_deg,
                focal_35mm_diagonal=K.focal_35mm_equiv("diagonal"), focal_35mm_long_side=K.focal_35mm_equiv("long_side"),
                fx=K.fx, fy=K.fy, cx=K.cx, cy=K.cy, distortion=None if cam.distortion is None else cam.distortion.to_dict())


def debug_table(*, cam: Camera, cam_label: str, observer, observer_source, ground_m, camera_height_m, dem_note, provenance: list, meta=None,
                auto=None, extra_rows=()):
    """Rows (item, value, source / note). ``provenance`` is a list of (parameter, value, source) as shown to the user."""
    import pandas as pd
    s = camera_summary(cam)
    rows = [("observer latitude", f"{observer[0]:.6f}", observer_source), ("observer longitude", f"{observer[1]:.6f}", observer_source),
            ("ground elevation (DEM) [m]", f"{ground_m:.1f}", dem_note), ("camera height above ground [m]", f"{camera_height_m:g}", "user/default"),
            ("observer eye elevation [m]", f"{ground_m + camera_height_m:.1f}", "ground + camera height")]
    if meta is not None and meta.values:
        for k in ("lat", "lon", "gps_altitude_m", "gps_accuracy_m", "heading_deg", "heading_ref", "orientation_tag", "focal_length_mm", "focal_length_35mm_mm", "digital_zoom_ratio", "device_model", "lens", "width", "height"):
            if meta.values.get(k) is not None:
                rows.append((f"EXIF {k}", str(meta.values[k]), f"source: {meta.source.get(k)}"))
    for name, val, src in provenance:
        rows.append((f"initial {name}", str(val), src))
    rows += [(f"{cam_label} image size", s["image"], ""), (f"{cam_label} yaw [deg, true north cw]", f"{s['yaw_deg']:.2f}", ""), (f"{cam_label} pitch [deg, up +]", f"{s['pitch_deg']:.2f}", ""),
             (f"{cam_label} roll [deg, + = right side down]", f"{s['roll_deg']:.2f}", ""), (f"{cam_label} horizontal FOV [deg]", f"{s['hfov_deg']:.2f}", "across the image WIDTH of the upright image"),
             (f"{cam_label} vertical FOV [deg]", f"{s['vfov_deg']:.2f}", "across the image HEIGHT of the upright image"), (f"{cam_label} diagonal FOV [deg]", f"{s['dfov_deg']:.2f}", ""),
             (f"{cam_label} focal length 35mm-equiv (diagonal conv.) [mm]", f"{s['focal_35mm_diagonal']:.2f}", "diagonal of the image = 43.27 mm"),
             (f"{cam_label} focal length 35mm-equiv (long-side conv.) [mm]", f"{s['focal_35mm_long_side']:.2f}", "long side = 36 mm; differs ~4% for 4:3"),
             (f"{cam_label} K: fx, fy [px]", f"{s['fx']:.1f}, {s['fy']:.1f}", ""), (f"{cam_label} K: cx, cy [px]", f"{s['cx']:.1f}, {s['cy']:.1f}", "pixel-centre convention (OpenCV)"),
             (f"{cam_label} distortion", str(s["distortion"]), "none by default (phone photos are usually already corrected)")]
    if auto is not None:
        rows.append(("auto: status", auto.status, "; ".join(auto.reasons) or "-"))
        if auto.confidence:
            rows.append(("auto: confidence", f"{auto.confidence['overall']:.3f}", str({k: round(v, 2) for k, v in auto.confidence['components'].items()})))
        if auto.result is not None:
            r = auto.result
            rows.append(("auto: matching cost (Cauchy, lower=better)", f"{r.cost:.3f}", f"{r.n_points} points, {len(r.candidates)} distinct candidates"))
            d = auto.confidence["details"] if auto.confidence else {}
            rows.append(("auto: tight-inlier share / rms", f"{d.get('inlier_frac', float('nan')):.2f} / {d.get('rms_inlier_px', float('nan')):.1f} px", ""))
        if auto.estimated_camera is not None:
            e = camera_summary(auto.estimated_camera)
            rows.append(("auto: optimiser result yaw/pitch/roll", f"{e['yaw_deg']:.2f} / {e['pitch_deg']:.2f} / {e['roll_deg']:.2f}", "even if rejected"))
            rows.append(("auto: optimiser result hfov/vfov", f"{e['hfov_deg']:.2f} / {e['vfov_deg']:.2f}", ""))
    rows += list(extra_rows)
    return pd.DataFrame(rows, columns=["item", "value", "source / note"])


def dem_bands_table(params: dict):
    """Which DEM dataset/zoom was used at which distance (from PanoramaResult.params)."""
    import pandas as pd
    from .dem.tiles import lonlat_to_pixel  # noqa: F401
    rows = []
    lat = params.get("lat", 37.5)
    zo = params.get("zoom_offset", 0)
    for i, (d0, d1, step, z) in enumerate(params["bands"]):
        if d0 >= params["max_distance_m"]:
            break
        zz = int(np.clip(z + zo, 1, 15))
        if i == 0 and params.get("use_5m_near"):
            zz = 15
        mpp = 40_075_016.686 * math.cos(math.radians(lat)) / (256 * 2 ** zz)
        rows.append(dict(distance_km=f"{d0 / 1000:g}-{min(d1, params['max_distance_m']) / 1000:g}", dataset="dem5a_png (5 m, falls back to dem_png)" if zz >= 15 else "dem_png (GSI DEM10B-based tiles)", zoom=zz,
                         tile_pixel_m=round(mpp, 1), sampling_step_m=step))
    return pd.DataFrame(rows)


def heading_report(meta_values: dict, meta_sources: dict | None = None, declination_deg: float | None = None) -> dict:
    """EXIF heading interpretation. ``declination_deg``: magnetic declination (east positive, west negative) used to convert a
    MAGNETIC heading to true north. When the reference is magnetic/unknown and no declination is given, the heading is
    flagged as possibly several degrees off (Japan: roughly 6-9 deg WEST, i.e. true = magnetic - ~7; verify with GSI's geomagnetic chart)."""
    h, ref = meta_values.get("heading_deg"), meta_values.get("heading_ref")
    out = dict(heading_deg=h, ref=ref, true_heading_deg=None, notes=[])
    if h is None:
        out["notes"].append("no EXIF heading: the heading must be found by search or entered by hand")
        return out
    if ref == "true":
        out["true_heading_deg"] = h % 360
        out["notes"].append("EXIF says TRUE north: used as is (phone compass accuracy is still often 5-20 deg)")
    elif declination_deg is not None:
        out["true_heading_deg"] = (h + declination_deg) % 360
        out["notes"].append(f"{ref or 'unknown reference'} heading converted with declination {declination_deg:+.1f} deg")
    else:
        out["true_heading_deg"] = h % 360
        out["notes"].append(f"reference is '{ref}': NOT converted to true north (no declination given) -> an error of several degrees is expected; compass error adds more")
    return out


def geometry_selfcheck(cam: Camera, *, tol: float = 1e-6) -> list:
    """Checks of the camera model for THIS camera. Returns a list of (name, ok, detail). Failures mean a bug, not a bad photo."""
    K, a = cam.intrinsics, cam.attitude
    res = []

    def add(name, ok, detail=""):
        res.append((name, bool(ok), detail))

    W, H = K.image_width, K.image_height
    u, v, z, ok = project_az_el(cam, a.yaw_deg, a.pitch_deg)
    add("optical axis (yaw, pitch) projects to the principal point", ok and abs(float(u) - K.cx) < 1e-6 and abs(float(v) - K.cy) < 1e-6, f"({float(u):.3f}, {float(v):.3f}) vs ({K.cx:.1f}, {K.cy:.1f})")
    add("hfov/vfov consistent with the image aspect (tan(h/2)/tan(v/2) = W/H for fx=fy)", abs(math.tan(math.radians(K.hfov_deg) / 2) / math.tan(math.radians(K.vfov_deg) / 2) - W / H * K.fy / K.fx) < 1e-6,
        f"hfov {K.hfov_deg:.2f}, vfov {K.vfov_deg:.2f} for {W}x{H}")
    add("portrait/landscape: the longer image side has the larger FOV", (K.hfov_deg > K.vfov_deg) == (W > H) or W == H, f"{'portrait' if H > W else 'landscape'}: hfov {K.hfov_deg:.1f}, vfov {K.vfov_deg:.1f}")
    az_e, el_e = pixel_to_az_el(cam, np.array([K.cx, K.cx + 100.0, K.cx]), np.array([K.cy, K.cy, K.cy - 100.0]))
    add("pixel -> ray -> pixel round trip", all(abs(x) < 1e-6 for x in np.r_[np.array(project_az_el(cam, az_e, el_e)[0]) - np.array([K.cx, K.cx + 100.0, K.cx]), np.array(project_az_el(cam, az_e, el_e)[1]) - np.array([K.cy, K.cy, K.cy - 100.0])]), "")
    c0 = cam.with_attitude(roll_deg=0.0)
    u1, v1, *_ = project_az_el(c0, a.yaw_deg + 3, a.pitch_deg)
    u2, v2, *_ = project_az_el(c0, a.yaw_deg, a.pitch_deg + 3)
    add("azimuth + 3 deg moves the point RIGHT (clockwise from north)", float(u1) > K.cx, f"du = {float(u1) - K.cx:+.1f} px")
    add("elevation + 3 deg moves the point UP", float(v2) < K.cy, f"dv = {float(v2) - K.cy:+.1f} px")
    ur, vr, *_ = project_az_el(cam.with_attitude(roll_deg=10.0), a.yaw_deg + 5, a.pitch_deg)
    ul, vl, *_ = project_az_el(cam.with_attitude(roll_deg=10.0), a.yaw_deg - 5, a.pitch_deg)
    add("positive roll: scene on the right goes UP, on the left goes DOWN", float(vr) < float(vl), f"v(right) {float(vr):.0f}, v(left) {float(vl):.0f}")
    ua, va, *_ = project_az_el(cam.with_attitude(yaw_deg=359.0, roll_deg=0.0), 1.0, a.pitch_deg)
    ub, vb, *_ = project_az_el(cam.with_attitude(yaw_deg=0.0, roll_deg=0.0), 2.0, a.pitch_deg)
    add("azimuth wrap: (yaw 359, az 1) equals (yaw 0, az 2)", abs(float(ua) - float(ub)) < 1e-6 and abs(float(va) - float(vb)) < 1e-6, f"du = {float(ua) - float(ub):.2e}")
    K2 = K.resized(max(1, W // 2), max(1, H // 2))
    c2 = Camera(K2, cam.attitude)
    ua, va, *_ = project_az_el(cam, a.yaw_deg + 4, a.pitch_deg + 2); ub, vb, *_ = project_az_el(c2, a.yaw_deg + 4, a.pitch_deg + 2)
    add("resize by 1/2 keeps the same direction on the same image fraction", abs((float(ua) + 0.5) / W - (float(ub) + 0.5) / K2.image_width) < 1e-3 and abs((float(va) + 0.5) / H - (float(vb) + 0.5) / K2.image_height) < 1e-3, "")
    Kz = K.zoomed(2.0)
    uz, *_ = project_az_el(Camera(Kz, cam.attitude), a.yaw_deg + 2, a.pitch_deg)
    add("2x zoom doubles the offset from the principal point (small angles)", abs((float(uz) - K.cx) / max(float(project_az_el(cam, a.yaw_deg + 2, a.pitch_deg)[0]) - K.cx, 1e-9) - 2.0) < 0.01, "")
    Kc = K.cropped(10, 20, W - 30, H - 40)
    uc, vc, *_ = project_az_el(Camera(Kc, cam.attitude), a.yaw_deg + 3, a.pitch_deg + 1); uo, vo, *_ = project_az_el(cam, a.yaw_deg + 3, a.pitch_deg + 1)
    add("crop shifts the principal point, not the focal length", abs((float(uo) - 10) - float(uc)) < 1e-6 and abs((float(vo) - 20) - float(vc)) < 1e-6, "")
    return res


def peak_table(cam: Camera, peaks, *, only_status=("visible", "undetermined"), max_rows: int = 40):
    """Where every database peak WOULD appear with this camera (even outside the image): name, elevation, distance, azimuth,
    elevation angle, predicted pixel, and how far outside the frame it is. A single glance shows whether the whole scene is
    shifted (e.g. the famous summit is 300 px right of the frame = a heading error of several degrees)."""
    import pandas as pd
    K = cam.intrinsics
    rows = []
    for p in peaks:
        if only_status and p.get("status") not in only_status:
            continue
        u, v, z, ok = project_az_el(cam, p["azimuth_deg"], p["elevation_deg"])
        if not bool(ok):
            rows.append(dict(name=p.get("name_ja"), elevation_m=p.get("elevation_m"), distance_km=p["distance_m"] / 1000, az_deg=p["azimuth_deg"], el_deg=p["elevation_deg"], u=np.nan, v=np.nan, position="behind the camera",
                             off_by_deg=((p["azimuth_deg"] - cam.attitude.yaw_deg + 180) % 360) - 180, status=p.get("status")))
            continue
        du = 0.0 if 0 <= u < K.image_width else (float(u) - (K.image_width - 1 if u >= K.image_width else 0))
        dv = 0.0 if 0 <= v < K.image_height else (float(v) - (K.image_height - 1 if v >= K.image_height else 0))
        where = "inside" if du == 0 and dv == 0 else f"outside by {abs(du):.0f} px {'right' if du > 0 else 'left'}" if du and not dv else f"outside by {abs(dv):.0f} px {'below' if dv > 0 else 'above'}" if dv and not du else "outside (corner)"
        rows.append(dict(name=p.get("name_ja"), elevation_m=p.get("elevation_m"), distance_km=p["distance_m"] / 1000, az_deg=p["azimuth_deg"], el_deg=p["elevation_deg"], u=float(u), v=float(v), position=where,
                         off_by_deg=((p["azimuth_deg"] - cam.attitude.yaw_deg + 180) % 360) - 180, status=p.get("status")))
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values("off_by_deg", key=lambda s: s.abs()).head(max_rows).reset_index(drop=True)
    return df.round(2)


def fov_footprint(cam: Camera, n: int = 60):
    """(az, el) polygon of the image border in world angles (pitch and roll tilt it)."""
    K = cam.intrinsics
    W, H = K.image_width, K.image_height
    us = np.r_[np.linspace(-0.5, W - 0.5, n), np.full(n, W - 0.5), np.linspace(W - 0.5, -0.5, n), np.full(n, -0.5)]
    vs = np.r_[np.full(n, -0.5), np.linspace(-0.5, H - 0.5, n), np.full(n, H - 0.5), np.linspace(H - 0.5, -0.5, n)]
    return pixel_to_az_el(cam, us, vs)
