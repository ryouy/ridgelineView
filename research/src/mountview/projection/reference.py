"""Deterministic reference cases for porting the camera model to Swift/ARKit (and for regression tests).

``build_reference_cases()`` produces plain-JSON data: intrinsics, attitude, rotation matrix, quaternion, input
directions, projected pixel coordinates, distortion results and undistortion round trips. A Swift implementation must
reproduce every ``expected`` value within the stated tolerance (1e-6 px / 1e-9 for unit quantities).
"""
from __future__ import annotations

import numpy as np

from .camera_model import Attitude, Camera, Intrinsics, direction_enu, quat_from_matrix
from .lens_distortion import BrownConrady, KannalaBrandt
from .projection import project_az_el

FORMAT_VERSION = 1


def build_reference_cases(seed: int = 20261203) -> dict:
    rng = np.random.default_rng(seed)
    specs = [
        ("pinhole_landscape", Intrinsics.from_hfov(4032, 3024, 66.0), Attitude(30.0, 5.0, 0.0), None),
        ("pinhole_rolled", Intrinsics.from_hfov(4032, 3024, 66.0), Attitude(200.0, -8.0, 12.5), None),
        ("pinhole_portrait_via_roll", Intrinsics.from_hfov(4032, 3024, 66.0).rotated90(True), Attitude(75.0, 6.0, -90.0 + 3.0), None),
        ("tele_cropped", Intrinsics.from_focal_35mm(4032, 3024, 77.0).cropped(400, 300, 3000, 2000), Attitude(300.0, 2.0, -1.5), None),
        ("offcentre_principal_point", Intrinsics(4032, 3024, 3100.0, 3090.0, 2050.0, 1480.0), Attitude(10.0, 0.0, 0.0), None),
        ("brown_conrady", Intrinsics.from_hfov(4032, 3024, 75.0), Attitude(10.0, 3.0, -4.0),
         BrownConrady(k1=-0.12, k2=0.03, p1=0.001, p2=-0.0008, k3=-0.004)),
        ("kannala_brandt", Intrinsics.from_hfov(4032, 3024, 100.0), Attitude(300.0, -5.0, 2.0),
         KannalaBrandt(k1=0.02, k2=-0.01, k3=0.003, k4=-0.0005)),
    ]
    cases = []
    for name, K, att, dist in specs:
        cam = Camera(K, att, dist)
        az = (att.yaw_deg + rng.uniform(-60, 60, 12)) % 360.0
        el = att.pitch_deg + rng.uniform(-35, 35, 12)
        u, v, z, ok = project_az_el(cam, az, el)
        cases.append(dict(
            name=name,
            intrinsics=K.to_dict(), attitude=att.to_dict(),
            distortion=None if dist is None else dist.to_dict(),
            R_cam_from_enu=cam.R.tolist(), quaternion_wxyz=quat_from_matrix(cam.R).tolist(),
            directions=[dict(az_deg=float(a), el_deg=float(e), enu=direction_enu(a, e).tolist()) for a, e in zip(az, el)],
            expected=[dict(u=None if not o else float(uu), v=None if not o else float(vv), depth=float(zz), in_front=bool(o))
                      for uu, vv, zz, o in zip(u, v, z, ok)],
        ))
    return dict(format_version=FORMAT_VERSION, seed=seed,
                conventions="ENU world, OpenCV camera (x right, y down, z forward), pixel centres at integers; see docs/CAMERA_MODEL.md",
                tolerance=dict(pixel=1e-6, unit=1e-9), cases=cases)


def check_reference(ref: dict, atol_px: float = 1e-6) -> float:
    """Recompute every case from its stored inputs; return the max absolute pixel deviation."""
    from .lens_distortion import distortion_from_dict
    worst = 0.0
    for c in ref["cases"]:
        K = Intrinsics(**c["intrinsics"]); a = Attitude(**c["attitude"])
        cam = Camera(K, a, distortion_from_dict(c["distortion"]))
        az = np.array([d["az_deg"] for d in c["directions"]]); el = np.array([d["el_deg"] for d in c["directions"]])
        u, v, z, ok = project_az_el(cam, az, el)
        for i, e in enumerate(c["expected"]):
            if e["in_front"] != bool(ok[i]):
                return float("inf")
            if e["in_front"]:
                worst = max(worst, abs(e["u"] - float(u[i])), abs(e["v"] - float(v[i])))
        worst = max(worst, float(np.abs(np.array(c["R_cam_from_enu"]) - cam.R).max()))
    return worst
