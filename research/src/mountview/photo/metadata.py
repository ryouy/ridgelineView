"""Photo loading (JPEG / PNG / HEIC-HEIF), EXIF orientation, EXIF metadata with provenance.

Every value carries a *source*: "exif" (read from the file), "user" (entered manually), "estimated" (derived from
other metadata) or "assumed" (default guess). Missing values stay ``None``; nothing is invented silently.
Personal photos and their GPS must never be committed: see .gitignore (data/user_photos/, research/results/user/).
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

from PIL import ExifTags, Image, ImageOps

from ..evaluation.photos import _dms, _rational
from ..projection.camera_model import Intrinsics

DEFAULT_ASSUMED_HFOV_DEG = 65.0     # used only when nothing else is known (typical phone main camera, landscape)


class PhotoError(ValueError):
    """The file is not a readable image."""


_HEIF_STATE = {"tried": False, "ok": False}


def register_heif() -> bool:
    """Enable HEIC/HEIF decoding when pillow-heif is installed. Returns availability."""
    if not _HEIF_STATE["tried"]:
        _HEIF_STATE["tried"] = True
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
            _HEIF_STATE["ok"] = True
        except Exception:
            _HEIF_STATE["ok"] = False
    return _HEIF_STATE["ok"]


@dataclass
class PhotoMeta:
    values: dict = field(default_factory=dict)
    source: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def get(self, key, default=None):
        v = self.values.get(key)
        return default if v is None else v

    def set(self, key, value, source):
        self.values[key] = value
        self.source[key] = source if value is not None else None

    def to_dict(self):
        return dict(values=self.values, source=self.source, warnings=self.warnings)


@dataclass
class LoadedPhoto:
    image: Image.Image            # RGB, upright (EXIF orientation applied)
    meta: PhotoMeta
    stored_size: tuple            # (w, h) as stored in the file
    orientation_applied: int      # EXIF Orientation tag value that was applied (1 = none)

    @property
    def size(self):
        return self.image.size


def _open(source):
    if isinstance(source, (str, Path)):
        src = str(source)
        if src.lower().endswith((".heic", ".heif", ".hif")):
            if not register_heif():
                raise PhotoError("HEIC/HEIF needs the 'pillow-heif' package (pip install pillow-heif)")
        else:
            register_heif()  # harmless; lets sniffed HEIC with odd extension open
        return Image.open(src)
    register_heif()
    if isinstance(source, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(source)))
    return Image.open(source)


def read_metadata(im: Image.Image) -> PhotoMeta:
    """EXIF -> PhotoMeta (values refer to the stored image; sizes are filled by load_image for the upright one)."""
    meta = PhotoMeta()
    try:
        exif = im.getexif()
        base = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
        sub = {ExifTags.TAGS.get(k, k): v for k, v in exif.get_ifd(ExifTags.IFD.Exif).items()}
        gps = {ExifTags.GPSTAGS.get(k, k): v for k, v in exif.get_ifd(ExifTags.IFD.GPSInfo).items()}
    except Exception as e:  # broken EXIF block must not kill the photo
        meta.warnings.append(f"EXIF unreadable: {type(e).__name__}")
        base, sub, gps = {}, {}, {}

    def put(key, value, src="exif"):
        if value is not None:
            meta.set(key, value, src)

    try:
        lat, lon = _dms(gps.get("GPSLatitude"), gps.get("GPSLatitudeRef")), _dms(gps.get("GPSLongitude"), gps.get("GPSLongitudeRef"))
    except Exception:
        lat = lon = None
        meta.warnings.append("GPS coordinates present but unparsable")
    if lat is not None and lon is not None and not (-90 <= lat <= 90 and -180 <= lon <= 180):
        meta.warnings.append("GPS coordinates out of range; ignored")
        lat = lon = None
    if (lat, lon) == (0.0, 0.0):
        meta.warnings.append("GPS is exactly (0, 0): treated as missing")
        lat = lon = None
    put("lat", lat); put("lon", lon)
    alt = _rational(gps.get("GPSAltitude"))
    if alt is not None and gps.get("GPSAltitudeRef") in (1, b"\x01"):
        alt = -alt
    put("gps_altitude_m", alt)                 # NOTE: phone GPS altitude is often tens of metres off; do not trust blindly
    put("gps_accuracy_m", _rational(gps.get("GPSHPositioningError")))
    hd = _rational(gps.get("GPSImgDirection"))
    ref = gps.get("GPSImgDirectionRef")
    put("heading_deg", None if hd is None else hd % 360.0)
    put("heading_ref", {"T": "true", "M": "magnetic"}.get(ref if isinstance(ref, str) else None))
    if hd is not None and meta.values.get("heading_ref") is None:
        meta.warnings.append("heading present without reference (true/magnetic) -> treat as uncertain")
    put("captured_at", str(sub.get("DateTimeOriginal") or base.get("DateTime") or "") or None)
    model, make = base.get("Model"), base.get("Make")
    put("device_model", (str(model).strip() if model else None))
    put("device_make", (str(make).strip() if make else None))
    put("lens", (str(sub.get("LensModel")).strip() if sub.get("LensModel") else None))
    put("focal_length_mm", _rational(sub.get("FocalLength")))
    put("focal_length_35mm_mm", _rational(sub.get("FocalLengthIn35mmFilm")))
    put("orientation_tag", base.get("Orientation"))
    zr = _rational(sub.get("DigitalZoomRatio"))
    put("digital_zoom_ratio", zr)
    return meta


def load_image(source, *, max_pixels: int | None = None) -> LoadedPhoto:
    """Open a photo, apply EXIF Orientation, convert to RGB and read metadata.

    Raises PhotoError for files that are not readable images. ``max_pixels`` downsizes huge images (keeps the aspect)
    and records the scale in meta ('downscale')."""
    try:
        im = _open(source)
        im.load()
    except PhotoError:
        raise
    except Exception as e:
        raise PhotoError(f"cannot read image: {type(e).__name__}: {e}") from e
    stored = im.size
    meta = read_metadata(im)
    orient = int(meta.values.get("orientation_tag") or 1)
    try:
        up = ImageOps.exif_transpose(im)
    except Exception:
        up = im
        meta.warnings.append("EXIF orientation could not be applied")
    up = up.convert("RGB")
    if max_pixels and up.size[0] * up.size[1] > max_pixels:
        s = (max_pixels / (up.size[0] * up.size[1])) ** 0.5
        up = up.resize((max(1, round(up.size[0] * s)), max(1, round(up.size[1] * s))), Image.LANCZOS)
        meta.values["downscale"] = s
    meta.set("width", up.size[0], "image")      # size of the upright image actually used
    meta.set("height", up.size[1], "image")
    return LoadedPhoto(up, meta, stored, orient)


def estimate_intrinsics(meta: PhotoMeta, width: int, height: int, *, hfov_deg: float | None = None,
                        f35_mm: float | None = None, convention: str = "diagonal"):
    """Pick intrinsics in priority order: explicit user hfov > user f35 > EXIF f35 > assumed default.
    Returns (Intrinsics, provenance dict with 'source' and 'note', list of warnings).
    The 35 mm-equivalent -> pixels step is only as good as the convention (diagonal vs long side differ ~4% for 4:3)."""
    warns = []
    if hfov_deg is not None:
        return Intrinsics.from_hfov(width, height, hfov_deg), dict(source="user", note=f"hfov={hfov_deg:.2f} deg"), warns
    f = f35_mm
    src = "user"
    if f is None:
        f = meta.get("focal_length_35mm_mm")
        src = "exif->estimated"
    if f:
        zr = meta.get("digital_zoom_ratio")
        if zr and zr > 1.01 and src != "user":
            warns.append(f"EXIF DigitalZoomRatio={zr:.2f}: FocalLengthIn35mmFilm may or may not include the crop")
        k = Intrinsics.from_focal_35mm(width, height, float(f), convention=convention)
        return k, dict(source=src, note=f"f35={f:.1f} mm ({convention} convention); estimated, fit to confirm"), warns
    warns.append(f"no focal length in EXIF: assuming hfov={DEFAULT_ASSUMED_HFOV_DEG:.0f} deg")
    return (Intrinsics.from_hfov(width, height, DEFAULT_ASSUMED_HFOV_DEG),
            dict(source="assumed", note=f"hfov={DEFAULT_ASSUMED_HFOV_DEG:.0f} deg default"), warns)
