"""Fast overlay for interactive manual alignment (OpenCV + PIL, no matplotlib).

A matplotlib figure takes ~0.3-0.8 s per redraw; this renderer draws on a pre-scaled copy of the photo and returns JPEG bytes
in tens of milliseconds, so sliders can be updated while they are dragged. Coordinates are always those of the FULL-RESOLUTION
photo (the preview scale is internal), so every printed pixel value refers to the original image.

Colours (RGB): DEM-predicted skyline = yellow, detected skyline = cyan, summit markers = white, user-clicked summits = magenta.
"""
from __future__ import annotations

import io
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..projection import Camera, in_image, project_az_el, project_skyline
from .labeled import japanese_font_path

DEM_COLOR = (255, 214, 0)
DET_COLOR = (0, 230, 255)
CLICK_COLOR = (255, 0, 220)


def _font(px: int):
    path = japanese_font_path()
    try:
        return ImageFont.truetype(path, px) if path else ImageFont.load_default()
    except Exception:
        return ImageFont.load_default()


class FastOverlay:
    def __init__(self, photo, *, max_px: int = 1100, jpeg_quality: int = 85):
        im = photo.convert("RGB") if hasattr(photo, "convert") else Image.fromarray(np.asarray(photo))
        self.full_size = im.size
        s = min(1.0, max_px / max(im.size))
        self.scale = s
        self.base = np.asarray(im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.LANCZOS) if s < 1 else im)
        self.quality = jpeg_quality
        self.last_ms = None
        self._fonts = {}

    @property
    def preview_size(self):
        return self.base.shape[1], self.base.shape[0]

    def _f(self, px):
        px = int(max(8, px))
        if px not in self._fonts:
            self._fonts[px] = _font(px)
        return self._fonts[px]

    def render(self, cam: Camera, *, az=None, el=None, detected=None, peaks=None, clicked=None, show_names=True, show_elev=True, show_dist=True,
               alpha: float = 0.95, line_px: float = 1.6, max_labels: int = 14, label_px: int | None = None, dem_color=DEM_COLOR,
               det_color=DET_COLOR, banner: str | None = None, as_array: bool = False):
        """cam: camera for the FULL-resolution image. az/el: predicted skyline. detected: (u, v) full-res detected skyline points.
        peaks: dicts with azimuth_deg, elevation_deg (+ name_ja, elevation_m, distance_m); clicked: [(u, v, label)] user clicks."""
        t0 = time.perf_counter()
        s = self.scale
        img = self.base.copy()
        h, w = img.shape[:2]
        th = max(1, int(round(line_px * max(1.0, w / 900.0))))
        layer = img.copy()
        if az is not None:
            for us, vs in project_skyline(cam, az, el, max_step_px=1.5)["segments"]:
                pts = np.stack([us * s, vs * s], axis=1)
                cv2.polylines(layer, [np.round(pts * 8).astype(np.int32)], False, dem_color, th, cv2.LINE_AA, shift=3)
        if detected is not None:
            du, dv = detected
            ok = np.isfinite(du) & np.isfinite(dv)
            for x, y in zip(du[ok][::3] * s, dv[ok][::3] * s):
                cv2.circle(layer, (int(round(x)), int(round(y))), max(1, th), det_color, -1, cv2.LINE_AA)
        img = cv2.addWeighted(layer, alpha, img, 1 - alpha, 0) if alpha < 1 else layer
        pil = None
        if peaks or clicked or banner:
            pil = Image.fromarray(img)
            dr = ImageDraw.Draw(pil, "RGBA")
            fpx = label_px or max(11, int(w / 60))
            font = self._f(fpx)
            boxes = []
            if peaks:
                items = []
                for p in peaks:
                    u, v, z, ok = project_az_el(cam, p["azimuth_deg"], p["elevation_deg"])
                    if bool(ok) and bool(in_image(cam, u, v)):
                        items.append((p, float(u) * s, float(v) * s))
                items.sort(key=lambda t: -(t[0].get("elevation_m") or 0))
                for p, x, y in items[:max_labels]:
                    r = max(2, int(w / 300))
                    dr.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255, 235), outline=(0, 0, 0, 200))
                    if not (show_names or show_elev or show_dist):
                        continue
                    lines = []
                    if show_names and p.get("name_ja"):
                        lines.append(p["name_ja"])
                    sub = []
                    if show_elev and p.get("elevation_m") is not None:
                        sub.append(f"{p['elevation_m']:,.0f} m")
                    if show_dist and p.get("distance_m") is not None:
                        sub.append(f"{p['distance_m'] / 1000:.1f} km")
                    if sub:
                        lines.append(" · ".join(sub))
                    if not lines:
                        continue
                    bb = [dr.textbbox((0, 0), t, font=font) for t in lines]
                    tw, thh = max(b[2] - b[0] for b in bb), sum(b[3] - b[1] + 3 for b in bb)
                    for lev in range(6):
                        ty = y - r - 6 - thh - lev * (thh + 6)
                        tx = min(max(x - tw / 2, 2), w - tw - 2)
                        box = (tx - 3, ty - 2, tx + tw + 3, ty + thh + 2)
                        if ty < 2 or any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]) for b in boxes):
                            continue
                        boxes.append((box[0], box[1], box[2], box[3]))
                        dr.line([x, y - r, x, ty + thh + 2], fill=(255, 255, 255, 190), width=1)
                        yy = ty
                        for t, b in zip(lines, bb):
                            dr.text((tx, yy), t, font=font, fill=(255, 255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0, 200))
                            yy += b[3] - b[1] + 3
                        break
            for (u, v, lab) in (clicked or []):
                x, y = u * s, v * s
                dr.line([x - 9, y, x + 9, y], fill=CLICK_COLOR + (255,), width=2); dr.line([x, y - 9, x, y + 9], fill=CLICK_COLOR + (255,), width=2)
                dr.text((x + 10, y - 8), lab, font=font, fill=CLICK_COLOR + (255,), stroke_width=2, stroke_fill=(0, 0, 0, 220))
            if banner:
                bf = self._f(max(11, int(w / 70)))
                bb = dr.textbbox((6, 6), banner, font=bf)
                dr.rectangle((bb[0] - 4, bb[1] - 3, bb[2] + 4, bb[3] + 3), fill=(0, 0, 0, 140)); dr.text((6, 6), banner, font=bf, fill=(255, 255, 255, 255))
            img = np.asarray(pil)
        self.last_ms = 1000 * (time.perf_counter() - t0)
        if as_array:
            return img
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, "JPEG", quality=self.quality)
        self.last_ms = 1000 * (time.perf_counter() - t0)
        return buf.getvalue()
