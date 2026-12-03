"""Ground-truth annotation formats (JSON) for skyline and summit positions in a photo.

Image coordinates: pixels, origin at the top-left of the *upright* image (after applying EXIF orientation),
x to the right, y downward. Annotations are made by a human on the photo, never generated from the DEM.

skyline: polyline [(x, y), ...] with strictly increasing x; the boundary between sky and non-sky.
         Segments the annotator could not see (cloud, haze, trees) are listed in ``uncertain_x_ranges``.
peaks:   {name_ja, peak_id(optional, DB id), x, y, visibility: "clear"|"partly_hidden"|"hidden_by_cloud"|"unsure"}
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

VISIBILITY = ("clear", "partly_hidden", "hidden_by_cloud", "unsure")
SCHEMA_VERSION = 1


@dataclass
class PeakAnnotation:
    name_ja: str
    x: float
    y: float
    peak_id: str | None = None
    visibility: str = "clear"


@dataclass
class SkylineAnnotation:
    photo_id: str
    image_width_px: int
    image_height_px: int
    skyline: list = field(default_factory=list)              # [[x, y], ...]
    uncertain_x_ranges: list = field(default_factory=list)   # [[x0, x1], ...]
    peaks: list = field(default_factory=list)                # list[PeakAnnotation]
    annotator: str | None = None
    schema_version: int = SCHEMA_VERSION
    uncertain_kinds: list = field(default_factory=list)      # optional, parallel to uncertain_x_ranges: 'cloud'|'tree'|'building'|'wire_pole'|'haze'|'other'


def validate_annotation(a: SkylineAnnotation) -> list[str]:
    """Return a list of problems (empty = valid)."""
    errs = []
    w, h = a.image_width_px, a.image_height_px
    if w <= 0 or h <= 0:
        errs.append("image size must be positive")
    xs = [p[0] for p in a.skyline]
    if len(a.skyline) < 2 and a.skyline:
        errs.append("skyline needs >= 2 points")
    if any(b <= a_ for a_, b in zip(xs, xs[1:])):
        errs.append("skyline x must be strictly increasing")
    for x, y in a.skyline:
        if not (0 <= x <= w and 0 <= y <= h):
            errs.append(f"skyline point outside image: ({x}, {y})")
            break
    for r in a.uncertain_x_ranges:
        if len(r) != 2 or r[0] >= r[1]:
            errs.append(f"bad uncertain range {r}")
    if a.uncertain_kinds and len(a.uncertain_kinds) != len(a.uncertain_x_ranges):
        errs.append("uncertain_kinds must be parallel to uncertain_x_ranges")
    for p in a.peaks:
        if not (0 <= p.x <= w and 0 <= p.y <= h):
            errs.append(f"peak '{p.name_ja}' outside image")
        if p.visibility not in VISIBILITY:
            errs.append(f"peak '{p.name_ja}': visibility must be one of {VISIBILITY}")
    return errs


def skyline_to_columns(a: SkylineAnnotation, width=None, mask_uncertain: bool = True):
    """Polyline -> y for every integer pixel column (NaN outside the annotated x-range or in uncertain ranges)."""
    w = int(width or a.image_width_px)
    cols = np.arange(w, dtype=float)
    if not a.skyline:
        return np.full(w, np.nan)
    xs, ys = np.array(a.skyline, dtype=float).T
    y = np.interp(cols, xs, ys, left=np.nan, right=np.nan)
    if mask_uncertain:
        for x0, x1 in a.uncertain_x_ranges:
            y[(cols >= x0) & (cols <= x1)] = np.nan
    return y


def save_annotation(a: SkylineAnnotation, path):
    errs = validate_annotation(a)
    if errs:
        raise ValueError("invalid annotation: " + "; ".join(errs))
    Path(path).write_text(json.dumps(asdict(a), ensure_ascii=False, indent=1))


def load_annotation(path) -> SkylineAnnotation:
    d = json.loads(Path(path).read_text())
    d["peaks"] = [PeakAnnotation(**p) for p in d.get("peaks", [])]
    return SkylineAnnotation(**d)
