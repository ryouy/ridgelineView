"""Lens distortion models, written from the published OpenCV formulas (no OpenCV dependency at run time;
OpenCV is used only in the tests as an independent reference).

All models act on *normalised* image-plane coordinates (x/z, y/z) -> distorted normalised coordinates, after which the
intrinsics K map to pixels. They never touch the 3-D rotation, so they cannot be applied twice by accident:
call ``distort`` exactly once, in forward projection. Photos from modern phones are normally ALREADY geometrically
corrected by the device (esp. the ultra-wide lens); the default for a photo is therefore ``None`` (no distortion).
Only estimate coefficients when a residual pattern says so (docs/ALIGNMENT.md, stage 4).

BrownConrady  : radial (k1, k2, k3) + tangential (p1, p2)   == cv2 "plumb bob" (5 coefficients)
KannalaBrandt : equidistant fisheye  theta_d = theta (1 + k1 th^2 + k2 th^4 + k3 th^6 + k4 th^8)  == cv2.fisheye
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class BrownConrady:
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0
    kind = "brown_conrady"

    def distort(self, x, y):
        x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
        r2 = x * x + y * y
        radial = 1 + self.k1 * r2 + self.k2 * r2 ** 2 + self.k3 * r2 ** 3
        xd = x * radial + 2 * self.p1 * x * y + self.p2 * (r2 + 2 * x * x)
        yd = y * radial + self.p1 * (r2 + 2 * y * y) + 2 * self.p2 * x * y
        return xd, yd

    def undistort(self, xd, yd, iterations: int = 30, tol: float = 1e-12):
        """Fixed-point inverse (converges for moderate distortion; not guaranteed beyond the monotonic radius)."""
        xd = np.asarray(xd, dtype=float); yd = np.asarray(yd, dtype=float)
        x, y = xd.copy(), yd.copy()
        for _ in range(iterations):
            r2 = x * x + y * y
            radial = 1 + self.k1 * r2 + self.k2 * r2 ** 2 + self.k3 * r2 ** 3
            dx = 2 * self.p1 * x * y + self.p2 * (r2 + 2 * x * x)
            dy = self.p1 * (r2 + 2 * y * y) + 2 * self.p2 * x * y
            xn, yn = (xd - dx) / radial, (yd - dy) / radial
            done = np.max(np.abs(xn - x) + np.abs(yn - y)) < tol
            x, y = xn, yn
            if done:
                break
        return x, y

    def valid_radius(self, r_max: float = 20.0) -> float:
        """Largest normalised radius (x/z, y/z) for which the radial polynomial is still monotonic, i.e. the model is
        a valid one-to-one map. Points farther out would fold back onto the image and are treated as not projectable."""
        if self.k1 == self.k2 == self.k3 == 0.0:
            return float("inf")
        r = np.linspace(0, r_max, 20001)
        rd = r * (1 + self.k1 * r ** 2 + self.k2 * r ** 4 + self.k3 * r ** 6)
        bad = np.flatnonzero(np.diff(rd) <= 0)
        return float(r[bad[0]]) if bad.size else float("inf")

    def cv_coeffs(self):
        return np.array([self.k1, self.k2, self.p1, self.p2, self.k3])

    def to_dict(self):
        return dict(kind=self.kind, **asdict(self))


@dataclass(frozen=True)
class KannalaBrandt:
    k1: float = 0.0
    k2: float = 0.0
    k3: float = 0.0
    k4: float = 0.0
    kind = "kannala_brandt"

    def _scale(self, theta):
        t2 = theta * theta
        return theta * (1 + self.k1 * t2 + self.k2 * t2 ** 2 + self.k3 * t2 ** 3 + self.k4 * t2 ** 4)

    def distort(self, x, y):
        """(x, y) = (X/Z, Y/Z) of a point in FRONT of the camera (Z > 0)."""
        x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
        r = np.hypot(x, y)
        theta = np.arctan(r)
        td = self._scale(theta)
        s = np.where(r > 1e-12, td / np.where(r > 1e-12, r, 1.0), 1.0 + 0 * r)
        return x * s, y * s

    def undistort(self, xd, yd, iterations: int = 50, tol: float = 1e-13):
        xd = np.asarray(xd, dtype=float); yd = np.asarray(yd, dtype=float)
        rd = np.hypot(xd, yd)
        theta = rd.copy()
        for _ in range(iterations):          # Newton on theta_d(theta) = rd
            t2 = theta * theta
            f = theta * (1 + self.k1 * t2 + self.k2 * t2 ** 2 + self.k3 * t2 ** 3 + self.k4 * t2 ** 4) - rd
            df = 1 + 3 * self.k1 * t2 + 5 * self.k2 * t2 ** 2 + 7 * self.k3 * t2 ** 3 + 9 * self.k4 * t2 ** 4
            step = f / df
            theta = theta - step
            if np.max(np.abs(step)) < tol:
                break
        r = np.tan(theta)
        s = np.where(rd > 1e-12, r / np.where(rd > 1e-12, rd, 1.0), 1.0 + 0 * rd)
        return xd * s, yd * s

    def cv_coeffs(self):
        return np.array([self.k1, self.k2, self.k3, self.k4])

    def to_dict(self):
        return dict(kind=self.kind, **asdict(self))


def distortion_from_dict(d):
    if d is None:
        return None
    d = dict(d)
    kind = d.pop("kind")
    return {"brown_conrady": BrownConrady, "kannala_brandt": KannalaBrandt}[kind](**d)


# ---- ideal (undistorted) alternatives used only for comparisons between projection families (notebook 06)
def equidistant_radius(theta):      # r = f * theta
    return np.asarray(theta, dtype=float)


def stereographic_radius(theta):    # r = 2 f tan(theta/2)
    return 2 * np.tan(np.asarray(theta, dtype=float) / 2)


def equisolid_radius(theta):        # r = 2 f sin(theta/2)
    return 2 * np.sin(np.asarray(theta, dtype=float) / 2)


def perspective_radius(theta):      # r = f tan(theta)
    return np.tan(np.asarray(theta, dtype=float))


def monotonic_max_radius(model: BrownConrady, r_max: float = 3.0, n: int = 3000) -> float:
    """Largest normalised radius up to which the radial map r -> r*(1+k1 r^2+...) is monotonic (invertible)."""
    r = np.linspace(0, r_max, n)
    rd = r * (1 + model.k1 * r ** 2 + model.k2 * r ** 4 + model.k3 * r ** 6)
    bad = np.where(np.diff(rd) <= 0)[0]
    return float(r[bad[0]]) if bad.size else float(r_max)
