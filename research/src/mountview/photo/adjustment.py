"""Save / reload manual (or automatic) camera adjustments per photo as JSON.

Stored under research/results/user/ which is git-ignored: the file contains the shooting location. Values record where they
came from (exif / user / estimated / assumed / auto) so an adjusted pose is never mistaken for measured metadata.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from ..projection import Attitude, Camera, Intrinsics
from ..projection.lens_distortion import distortion_from_dict

SCHEMA_VERSION = 1


def adjustment_dict(photo_id, observer, camera: Camera, *, observer_ground_m=None, camera_height_m=None, provenance=None,
                    method="manual", notes=None, image_size=None, extra=None):
    return dict(schema_version=SCHEMA_VERSION, photo_id=photo_id, saved_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                method=method, observer=dict(lat=observer[0], lon=observer[1], ground_m=observer_ground_m, camera_height_m=camera_height_m),
                camera=camera.to_dict(), provenance=provenance or {}, notes=notes, image_size=image_size, extra=extra or {})


def save_adjustment(path, d):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d, ensure_ascii=False, indent=1))
    return path


def load_adjustment(path):
    d = json.loads(Path(path).read_text())
    if d.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported adjustment schema {d.get('schema_version')}")
    c = d["camera"]
    cam = Camera(Intrinsics(**c["intrinsics"]), Attitude(**c["attitude"]), distortion_from_dict(c.get("distortion")))
    return d, cam
