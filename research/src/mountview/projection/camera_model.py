"""Camera model: intrinsics, attitude (yaw/pitch/roll), rotation matrices and quaternions.

Conventions (see docs/CAMERA_MODEL.md -- keep in sync):

World frame   ENU: x = East, y = North, z = Up (right-handed). A direction with azimuth ``az`` (clockwise from true
              north, deg) and elevation ``el`` (up positive, deg) is
                  d = (sin az * cos el,  cos az * cos el,  sin el).
Camera frame  OpenCV convention: x = image right, y = image down, z = forward (optical axis). Right-handed.
Pixels        (u, v), u to the right, v downward. Pixel *centres* lie on integer coordinates (OpenCV convention),
              so the default principal point of a W x H image is ((W-1)/2, (H-1)/2).
              ARKit/graphics APIs measure from the image corner: cx_arkit = cx + 0.5, cy_arkit = cy + 0.5.
Attitude      yaw   = azimuth of the optical axis (clockwise from north, deg),
              pitch = elevation of the optical axis (up positive, deg),
              roll  = rotation about the optical axis; POSITIVE roll lowers the camera's right-hand side
                      (clockwise tilt seen from behind the camera), so the horizon rises on the right of the image.
              Order: the optical axis is first pointed by (yaw, pitch); roll then spins about that axis.
R_cam_from_enu maps ENU vectors to camera vectors: x_cam = R @ v_enu. Rows of R are the camera's right, down
and forward axes expressed in ENU.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace

import numpy as np

FULL_FRAME_DIAGONAL_MM = math.hypot(36.0, 24.0)  # 43.2666...


# ---------------------------------------------------------------- rotations
def direction_enu(az_deg, el_deg):
    """Unit vectors (...,3) in ENU for azimuth/elevation in degrees (broadcasting)."""
    az = np.radians(np.asarray(az_deg, dtype=float))
    el = np.radians(np.asarray(el_deg, dtype=float))
    az, el = np.broadcast_arrays(az, el)
    ce = np.cos(el)
    return np.stack([np.sin(az) * ce, np.cos(az) * ce, np.sin(el)], axis=-1)


def az_el_from_enu(v):
    """Inverse of direction_enu. Returns (az in [0,360), el) in degrees."""
    v = np.asarray(v, dtype=float)
    az = np.degrees(np.arctan2(v[..., 0], v[..., 1])) % 360.0
    el = np.degrees(np.arctan2(v[..., 2], np.hypot(v[..., 0], v[..., 1])))
    return az, el


def rotation_enu_to_cam(yaw_deg: float, pitch_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """3x3 matrix R with x_cam = R @ v_enu (see module docstring for conventions)."""
    y, p, r = (math.radians(a) for a in (yaw_deg, pitch_deg, roll_deg))
    fwd = np.array([math.sin(y) * math.cos(p), math.cos(y) * math.cos(p), math.sin(p)])
    right0 = np.array([math.cos(y), -math.sin(y), 0.0])
    down0 = np.cross(fwd, right0)
    right = right0 * math.cos(r) + down0 * math.sin(r)
    down = down0 * math.cos(r) - right0 * math.sin(r)
    return np.stack([right, down, fwd])


def attitude_from_matrix(R: np.ndarray):
    """Inverse of rotation_enu_to_cam -> (yaw in [0,360), pitch, roll) in degrees.
    Pitch is clamped to [-90, 90]; at |pitch| = 90 yaw/roll are not separable (gimbal lock): roll is returned as 0."""
    R = np.asarray(R, dtype=float)
    right, down, fwd = R[0], R[1], R[2]
    pitch = math.asin(float(np.clip(fwd[2], -1.0, 1.0)))
    if abs(fwd[2]) > 1 - 1e-12:  # looking straight up/down
        yaw = math.atan2(right[0], right[1]) if fwd[2] < 0 else math.atan2(-right[0], -right[1])
        return math.degrees(yaw) % 360.0, math.degrees(pitch), 0.0
    yaw = math.atan2(fwd[0], fwd[1])
    right0 = np.array([math.cos(yaw), -math.sin(yaw), 0.0])
    down0 = np.cross(fwd, right0)
    roll = math.atan2(float(np.dot(right, down0)), float(np.dot(right, right0)))
    return math.degrees(yaw) % 360.0, math.degrees(pitch), math.degrees(roll)


def quat_from_matrix(R: np.ndarray) -> np.ndarray:
    """Unit quaternion (w, x, y, z) for rotation matrix R (Shepperd's method; w >= 0)."""
    R = np.asarray(R, dtype=float)
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def matrix_from_quat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rotvec_from_matrix(R: np.ndarray) -> np.ndarray:
    """Rodrigues vector (axis*angle, rad) of R (for OpenCV rvec: x_cam = R @ X)."""
    import cv2
    return cv2.Rodrigues(np.asarray(R, dtype=float))[0].ravel()


# ---------------------------------------------------------------- intrinsics
@dataclass(frozen=True)
class Intrinsics:
    """Pinhole intrinsics in pixels (OpenCV pixel-centre convention)."""
    image_width: int
    image_height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self):
        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError("image size must be positive")
        if not (self.fx > 0 and self.fy > 0):
            raise ValueError("focal lengths must be positive")

    # --- constructors
    @classmethod
    def from_hfov(cls, width: int, height: int, hfov_deg: float, *, cx=None, cy=None, square_pixels=True):
        """Focal length from the horizontal field of view (angle subtended by the full image width,
        i.e. fx = (W/2)/tan(hfov/2))."""
        if not (0 < hfov_deg < 180):
            raise ValueError("hfov must be in (0, 180) deg for a perspective camera")
        fx = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        return cls(width, height, fx, fx, (width - 1) / 2 if cx is None else cx, (height - 1) / 2 if cy is None else cy)

    @classmethod
    def from_focal_35mm(cls, width: int, height: int, f35_mm: float, *, convention: str = "diagonal", **kw):
        """Intrinsics from a 35 mm-equivalent focal length.

        convention="diagonal"  : the image *diagonal* subtends the 35 mm frame diagonal (43.27 mm). Correct when the
                                 35 mm equivalent is defined on the actual image crop (any aspect ratio).
        convention="long_side" : the longer image side corresponds to 36 mm (assumes a 3:2 frame).
        The two differ by ~4% for 4:3 images; which one a device uses is NOT known from EXIF -> treat as an estimate."""
        if f35_mm <= 0:
            raise ValueError("focal length must be positive")
        if convention == "diagonal":
            f = f35_mm * math.hypot(width, height) / FULL_FRAME_DIAGONAL_MM
        elif convention == "long_side":
            f = f35_mm * max(width, height) / 36.0
        else:
            raise ValueError("convention must be 'diagonal' or 'long_side'")
        return cls(width, height, f, f, kw.get("cx", (width - 1) / 2), kw.get("cy", (height - 1) / 2))

    @classmethod
    def from_focal_mm(cls, width: int, height: int, f_mm: float, sensor_width_mm: float, **kw):
        f = f_mm * width / sensor_width_mm
        return cls(width, height, f, f, kw.get("cx", (width - 1) / 2), kw.get("cy", (height - 1) / 2))

    # --- derived
    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    @property
    def hfov_deg(self) -> float:
        """Horizontal FOV across the full image width (principal point may be off-centre: angles on each side differ)."""
        return math.degrees(math.atan(self.cx_left_extent / self.fx) + math.atan(self.cx_right_extent / self.fx))

    @property
    def vfov_deg(self) -> float:
        return math.degrees(math.atan(self.cy_top_extent / self.fy) + math.atan(self.cy_bottom_extent / self.fy))

    # image extent measured from the pixel-edge convention: the image spans [-0.5, W-0.5]
    @property
    def cx_left_extent(self): return self.cx + 0.5
    @property
    def cx_right_extent(self): return self.image_width - 0.5 - self.cx
    @property
    def cy_top_extent(self): return self.cy + 0.5
    @property
    def cy_bottom_extent(self): return self.image_height - 0.5 - self.cy

    @property
    def dfov_deg(self) -> float:
        d = math.hypot(self.image_width / self.fx, self.image_height / self.fy)
        return math.degrees(2 * math.atan(d / 2))

    @property
    def aspect(self) -> float:
        return self.image_width / self.image_height

    def focal_35mm_equiv(self, convention="diagonal") -> float:
        f = (self.fx + self.fy) / 2
        if convention == "diagonal":
            return f * FULL_FRAME_DIAGONAL_MM / math.hypot(self.image_width, self.image_height)
        return f * 36.0 / max(self.image_width, self.image_height)

    # --- transformations that return new intrinsics
    def zoomed(self, factor: float) -> "Intrinsics":
        """Digital zoom about the principal point at constant output size (focal length x factor)."""
        if factor <= 0:
            raise ValueError("zoom factor must be positive")
        return replace(self, fx=self.fx * factor, fy=self.fy * factor)

    def cropped(self, x0: float, y0: float, width: int, height: int) -> "Intrinsics":
        """Crop window with top-left pixel (x0, y0); the principal point shifts, focal lengths are unchanged."""
        return replace(self, image_width=int(width), image_height=int(height), cx=self.cx - x0, cy=self.cy - y0)

    def resized(self, width: int, height: int) -> "Intrinsics":
        """Resample to a new size (same field of view). Pixel-centre convention => the edge maps to edge."""
        sx, sy = width / self.image_width, height / self.image_height
        return Intrinsics(int(width), int(height), self.fx * sx, self.fy * sy,
                          (self.cx + 0.5) * sx - 0.5, (self.cy + 0.5) * sy - 0.5)

    def rotated90(self, clockwise: bool = True) -> "Intrinsics":
        """Intrinsics after rotating the *image* by 90 degrees. Together with a roll change of -90 (clockwise image
        rotation) / +90 (counter-clockwise) of the attitude this is exactly equivalent to rotating the rendered image
        (positive roll turns the scene counter-clockwise on screen)."""
        W, H = self.image_width, self.image_height
        if clockwise:   # (u, v) -> (H-1-v, u)
            return Intrinsics(H, W, self.fy, self.fx, H - 1 - self.cy, self.cx)
        return Intrinsics(H, W, self.fy, self.fx, self.cy, W - 1 - self.cx)  # (u, v) -> (v, W-1-u)

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class Attitude:
    yaw_deg: float
    pitch_deg: float
    roll_deg: float = 0.0

    @property
    def R(self) -> np.ndarray:
        return rotation_enu_to_cam(self.yaw_deg, self.pitch_deg, self.roll_deg)

    @property
    def quaternion(self) -> np.ndarray:
        return quat_from_matrix(self.R)

    @classmethod
    def from_matrix(cls, R):
        y, p, r = attitude_from_matrix(R)
        return cls(y, p, r)

    def to_dict(self):
        return asdict(self)


@dataclass
class Camera:
    """Intrinsics + attitude + optional lens distortion. The camera sits at the ENU origin (the observer)."""
    intrinsics: Intrinsics
    attitude: Attitude
    distortion: object | None = None    # lens_distortion.BrownConrady | KannalaBrandt | None

    @property
    def R(self):
        return self.attitude.R

    def with_attitude(self, **kw) -> "Camera":
        return Camera(self.intrinsics, replace(self.attitude, **kw), self.distortion)

    def with_intrinsics(self, intrinsics: Intrinsics) -> "Camera":
        return Camera(intrinsics, self.attitude, self.distortion)

    def to_dict(self):
        return dict(intrinsics=self.intrinsics.to_dict(), attitude=self.attitude.to_dict(),
                    distortion=None if self.distortion is None else self.distortion.to_dict())
