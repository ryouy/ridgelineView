"""Photo capture records and EXIF extraction for real-scenery evaluation (spec 17.1, 22.2).

Nothing here fabricates data: unknown values stay ``None``. EXIF may lack any of these fields.
Heading from EXIF (GPSImgDirection) is magnetic or true depending on GPSImgDirectionRef; the reference is kept.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from PIL import ExifTags, Image

RECORD_FIELDS = [f for f in (
    "photo_id file_name location_id captured_at_local lat lon gps_horizontal_accuracy_m observer_ground_m "
    "observer_altitude_m camera_height_m device_model lens focal_length_mm focal_length_35mm_mm zoom_factor "
    "image_width_px image_height_px exif_orientation intrinsics_fx_px intrinsics_fy_px intrinsics_cx_px "
    "intrinsics_cy_px heading_deg heading_ref pitch_deg roll_deg weather visibility_note visible_peaks_note "
    "split notes").split()]


@dataclass
class PhotoRecord:
    photo_id: str
    file_name: str | None = None
    location_id: str | None = None          # group id: split train/test by location, never by photo
    captured_at_local: str | None = None
    lat: float | None = None
    lon: float | None = None
    gps_horizontal_accuracy_m: float | None = None
    observer_ground_m: float | None = None
    observer_altitude_m: float | None = None
    camera_height_m: float | None = None
    device_model: str | None = None
    lens: str | None = None
    focal_length_mm: float | None = None
    focal_length_35mm_mm: float | None = None
    zoom_factor: float | None = None
    image_width_px: int | None = None
    image_height_px: int | None = None
    exif_orientation: int | None = None
    intrinsics_fx_px: float | None = None
    intrinsics_fy_px: float | None = None
    intrinsics_cx_px: float | None = None
    intrinsics_cy_px: float | None = None
    heading_deg: float | None = None
    heading_ref: str | None = None           # "true" | "magnetic" | None
    pitch_deg: float | None = None
    roll_deg: float | None = None
    weather: str | None = None
    visibility_note: str | None = None
    visible_peaks_note: str | None = None    # names the photographer can confirm by eye
    split: str | None = None                 # "dev" | "test" | None
    notes: str | None = None
    exif_raw_keys: list = field(default_factory=list)


def _rational(v):
    try:
        return float(v)
    except Exception:
        return None


def _dms(v, ref):
    if v is None or len(v) != 3:
        return None
    d = _rational(v[0]) + _rational(v[1]) / 60.0 + _rational(v[2]) / 3600.0
    return -d if ref in ("S", "W") else d


def extract_exif(path) -> dict:
    """Return a dict of the EXIF fields relevant to MountViewAR (missing -> None)."""
    im = Image.open(path)
    w, h = im.size
    exif = im.getexif()
    base = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
    sub = {ExifTags.TAGS.get(k, k): v for k, v in exif.get_ifd(ExifTags.IFD.Exif).items()}
    gps = {ExifTags.GPSTAGS.get(k, k): v for k, v in exif.get_ifd(ExifTags.IFD.GPSInfo).items()}
    alt = _rational(gps.get("GPSAltitude"))
    if alt is not None and gps.get("GPSAltitudeRef") in (1, b"\x01"):
        alt = -alt
    heading = _rational(gps.get("GPSImgDirection"))
    ref = gps.get("GPSImgDirectionRef")
    return dict(
        image_width_px=w, image_height_px=h, exif_orientation=base.get("Orientation"),
        device_model=(str(base.get("Model")).strip() if base.get("Model") else None),
        lens=(str(sub.get("LensModel")).strip() if sub.get("LensModel") else None),
        captured_at_local=str(sub.get("DateTimeOriginal") or base.get("DateTime") or "") or None,
        focal_length_mm=_rational(sub.get("FocalLength")),
        focal_length_35mm_mm=_rational(sub.get("FocalLengthIn35mmFilm")),
        lat=_dms(gps.get("GPSLatitude"), gps.get("GPSLatitudeRef")),
        lon=_dms(gps.get("GPSLongitude"), gps.get("GPSLongitudeRef")),
        observer_altitude_m=alt, heading_deg=heading,
        heading_ref={"T": "true", "M": "magnetic"}.get(ref if isinstance(ref, str) else None),
        exif_raw_keys=sorted(str(k) for k in list(base) + list(sub) + list(gps)),
    )


def new_record_from_photo(path, photo_id=None, **manual) -> PhotoRecord:
    """EXIF-prefilled record; ``manual`` values (location_id, camera_height_m, ...) override EXIF."""
    info = extract_exif(path)
    rec = PhotoRecord(photo_id=photo_id or Path(path).stem, file_name=Path(path).name)
    for k, v in {**info, **manual}.items():
        if not hasattr(rec, k):
            raise KeyError(f"unknown field: {k}")
        setattr(rec, k, v)
    return rec


def save_record(rec: PhotoRecord, path):
    Path(path).write_text(json.dumps(asdict(rec), ensure_ascii=False, indent=1))


def load_record(path) -> PhotoRecord:
    d = json.loads(Path(path).read_text())
    allowed = {f.name for f in fields(PhotoRecord)}
    unknown = set(d) - allowed
    if unknown:
        raise KeyError(f"unknown fields in record: {sorted(unknown)}")
    return PhotoRecord(**d)


def split_by_location(records, test_fraction=0.3, seed=0):
    """Assign split by *location_id* (whole locations go to dev or test). Returns {photo_id: split}."""
    import random
    locs = sorted({r.location_id or r.photo_id for r in records})
    rnd = random.Random(seed)
    rnd.shuffle(locs)
    n_test = max(1, round(len(locs) * test_fraction)) if len(locs) > 1 else 0
    test = set(locs[:n_test])
    return {r.photo_id: ("test" if (r.location_id or r.photo_id) in test else "dev") for r in records}
