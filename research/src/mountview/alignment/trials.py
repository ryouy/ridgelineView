"""Utilities for alignment trial experiments: perturbed cameras, outcome classification, counts + Wilson intervals.

Outcome categories (every trial falls in exactly one):
    success                   accepted AND the pose is within the success criteria
    false correction          accepted but the pose is outside the criteria            <- the dangerous one
    rejected (pose was wrong) refused, and the optimiser's pose really was wrong       <- correct refusal
    rejected (pose was right) refused although the optimiser's pose was right         <- unnecessary refusal
    no_skyline                too few usable skyline points; no alignment attempted
    error                     an exception occurred
"""
from __future__ import annotations

import math

import numpy as np

from ..projection import Attitude, Camera, Intrinsics

SUCCESS = dict(yaw=0.3, pitch=0.3, roll=0.5, fov_frac=0.02)      # synthetic-image criteria (degrees, fraction)
OUTCOMES = ["success", "false correction", "rejected (pose was wrong)", "rejected (pose was right)", "no_skyline", "error"]


def perturbed_camera(base: Camera, dyaw=0.0, dpitch=0.0, droll=0.0, dfov=0.0) -> Camera:
    """Initial camera = truth + errors; dfov is the fractional error of the field-of-view / focal length (f' = f/(1+dfov))."""
    K = base.intrinsics
    hf = np.degrees(2 * np.arctan(K.image_width / 2 / K.fx))
    K2 = Intrinsics.from_hfov(K.image_width, K.image_height, np.degrees(2 * np.arctan(np.tan(np.radians(hf / 2)) / (1 + dfov))))
    a = base.attitude
    return Camera(K2, Attitude(a.yaw_deg + dyaw, a.pitch_deg + dpitch, a.roll_deg + droll))


def pose_error(cam: Camera, truth: Camera) -> dict:
    a, b = cam.attitude, truth.attitude
    return dict(yaw=((a.yaw_deg - b.yaw_deg + 180) % 360) - 180, pitch=a.pitch_deg - b.pitch_deg, roll=a.roll_deg - b.roll_deg,
                fov_frac=cam.intrinsics.fx / truth.intrinsics.fx - 1)


def is_success(e: dict, crit: dict = SUCCESS) -> bool:
    return abs(e["yaw"]) < crit["yaw"] and abs(e["pitch"]) < crit["pitch"] and abs(e["roll"]) < crit["roll"] and abs(e["fov_frac"]) < crit["fov_frac"]


def classify(status: str, pose_ok: bool | None) -> str:
    if status == "error":
        return "error"
    if status == "no_skyline":
        return "no_skyline"
    if status == "accepted":
        return "success" if pose_ok else "false correction"
    return "rejected (pose was right)" if pose_ok else "rejected (pose was wrong)"


def wilson(k: int, n: int, z: float = 1.96):
    """95% Wilson score interval for a proportion (k of n)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def outcome_table(df, by=None):
    """Counts, percentages and Wilson 95% intervals per outcome (optionally per group). df needs an 'outcome' column."""
    import pandas as pd
    rows = []
    groups = [("all", df)] if by is None else list(df.groupby(by))
    for name, g in groups:
        n = len(g)
        for o in OUTCOMES:
            k = int((g.outcome == o).sum())
            lo, hi = wilson(k, n)
            rows.append(dict(group=name if by else "all", outcome=o, count=k, n=n, percent=100.0 * k / n if n else float("nan"), ci95_low=100 * lo, ci95_high=100 * hi))
    return pd.DataFrame(rows)


def draw_initial_errors(rng, n, yaw=20.0, pitch=10.0, roll=5.0, fov=0.2):
    return [dict(dyaw=rng.uniform(-yaw, yaw), dpitch=rng.uniform(-pitch, pitch), droll=rng.uniform(-roll, roll), dfov=rng.uniform(-fov, fov)) for _ in range(n)]
