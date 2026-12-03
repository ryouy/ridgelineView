"""GSI elevation tiles: coordinates, PNG decoding, polite cached fetching, sampling.

Tile scheme: Web Mercator XYZ, 256x256 px, x east, y south.
PNG decoding per GSI spec (https://maps.gsi.go.jp/development/demtile.html):
    n = R*2^16 + G*2^8 + B
    n <  2^23 : h = n * 0.01 m
    n == 2^23 : invalid (R,G,B)=(128,0,0)
    n >  2^23 : h = (n - 2^24) * 0.01 m
Invalid / missing values become NaN (never 0 m).
"""
from __future__ import annotations

import hashlib
import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import requests
from PIL import Image

GSI_DEM_PNG_URL = "https://cyberjapandata.gsi.go.jp/xyz/{dataset}/{z}/{x}/{y}.png"
TILE_SIZE = 256
MAX_LAT = 85.0511287798066
USER_AGENT = "MountViewAR-research/0.1 (terrain research; polite client)"
_MAX_PNG_BYTES = 2_000_000  # tiles are ~100 KB; reject absurd payloads


# ---------------------------------------------------------------- coordinates
def lonlat_to_pixel(lon, lat, z):
    """Global Web-Mercator pixel coordinates (float) at zoom z."""
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.clip(np.asarray(lat, dtype=np.float64), -MAX_LAT, MAX_LAT)
    scale = TILE_SIZE * (2.0**z)
    px = (lon + 180.0) / 360.0 * scale
    s = np.sin(np.radians(lat))
    py = (0.5 - np.log((1.0 + s) / (1.0 - s)) / (4.0 * np.pi)) * scale
    return px, py


def pixel_to_lonlat(px, py, z):
    scale = TILE_SIZE * (2.0**z)
    px = np.asarray(px, dtype=np.float64)
    py = np.asarray(py, dtype=np.float64)
    lon = px / scale * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1.0 - 2.0 * py / scale))))
    return lon, lat


def lonlat_to_tile(lon, lat, z):
    px, py = lonlat_to_pixel(lon, lat, z)
    return np.floor(px / TILE_SIZE).astype(np.int64), np.floor(py / TILE_SIZE).astype(np.int64)


def tile_to_lonlat(x, y, z):
    """Lon/lat of the tile's north-west corner."""
    return pixel_to_lonlat(np.asarray(x) * TILE_SIZE, np.asarray(y) * TILE_SIZE, z)


def meters_per_pixel(lat, z):
    return 2.0 * np.pi * 6378137.0 * np.cos(np.radians(lat)) / (TILE_SIZE * (2.0**z))


# -------------------------------------------------------------------- decoding
def decode_dem_png(rgb: np.ndarray) -> np.ndarray:
    """(H,W,3) uint8 -> (H,W) float32 metres, NaN where invalid."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError(f"expected (H,W,3) array, got {rgb.shape}")
    r = rgb[..., 0].astype(np.int64)
    g = rgb[..., 1].astype(np.int64)
    b = rgb[..., 2].astype(np.int64)
    n = r * 65536 + g * 256 + b
    h = np.where(n < 8388608, n, n - 16777216).astype(np.float64) * 0.01
    h[n == 8388608] = np.nan
    return h.astype(np.float32)


def encode_dem_png(h: np.ndarray) -> np.ndarray:
    """Inverse of decode (for tests / synthetic terrain). NaN -> (128,0,0)."""
    h = np.asarray(h, dtype=np.float64)
    n = np.rint(np.nan_to_num(h, nan=83886.08) * 100.0).astype(np.int64)
    n = np.where(n < 0, n + 16777216, n)
    n = np.where(np.isnan(h), 8388608, n)
    return np.stack([(n >> 16) & 255, (n >> 8) & 255, n & 255], axis=-1).astype(np.uint8)


# ----------------------------------------------------------------------- fetch
@dataclass
class FetchStats:
    requests: int = 0
    cache_hits: int = 0
    not_found: int = 0
    bytes_downloaded: int = 0
    seconds_network: float = 0.0
    errors: int = 0
    tiles_used: set = field(default_factory=set)

    def as_dict(self):
        return {
            "requests": self.requests, "cache_hits": self.cache_hits,
            "not_found": self.not_found, "bytes_downloaded": self.bytes_downloaded,
            "seconds_network": round(self.seconds_network, 3), "errors": self.errors,
            "unique_tiles": len(self.tiles_used),
        }


class TileStore:
    """Disk + memory cached GSI tile fetcher.

    Polite by design (spec 26.3): bounded concurrency, timeout, exponential
    backoff, de-duplication of in-flight requests, on-disk cache, 404 caching.
    """

    def __init__(self, cache_dir="research/.cache/gsi", max_workers=4, timeout=15.0,
                 retries=3, url_template=GSI_DEM_PNG_URL, session=None, offline=False):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_workers = max_workers
        self.timeout = timeout
        self.retries = retries
        self.url_template = url_template
        self.offline = offline
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.stats = FetchStats()
        self._mem: dict[tuple, np.ndarray | None] = {}
        self._lock = threading.Lock()

    def _path(self, dataset, z, x, y):
        return self.cache_dir / dataset / str(z) / str(x) / f"{y}.png"

    def _download(self, dataset, z, x, y):
        url = self.url_template.format(dataset=dataset, z=z, x=x, y=y)
        delay = 1.0
        for attempt in range(self.retries + 1):
            t0 = time.perf_counter()
            try:
                r = self.session.get(url, timeout=self.timeout, stream=True)
                body = r.raw.read(_MAX_PNG_BYTES + 1, decode_content=True) if r.status_code == 200 else b""
                dt = time.perf_counter() - t0
                with self._lock:
                    self.stats.requests += 1
                    self.stats.seconds_network += dt
                if r.status_code == 404:
                    with self._lock:
                        self.stats.not_found += 1
                    return None
                if r.status_code == 200:
                    if len(body) > _MAX_PNG_BYTES:
                        raise ValueError("tile payload too large")
                    with self._lock:
                        self.stats.bytes_downloaded += len(body)
                    return body
                if r.status_code not in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"HTTP {r.status_code} for {url}")
            except (requests.RequestException, ValueError):
                pass
            if attempt < self.retries:
                time.sleep(delay)
                delay *= 2
        with self._lock:
            self.stats.errors += 1
        raise RuntimeError(f"failed to fetch {url}")

    def get(self, dataset: str, z: int, x: int, y: int):
        """Return (256,256) float32 metres (NaN = invalid) or None if no tile."""
        key = (dataset, z, x, y)
        with self._lock:
            if key in self._mem:
                self.stats.tiles_used.add(key)
                return self._mem[key]
        path = self._path(dataset, z, x, y)
        marker = path.with_suffix(".404")
        arr = None
        if path.exists():
            try:
                arr = self._decode(path.read_bytes())
                with self._lock:
                    self.stats.cache_hits += 1
            except Exception:  # corrupted cache: refetch only this tile
                path.unlink(missing_ok=True)
        if arr is None and marker.exists():
            with self._lock:
                self.stats.cache_hits += 1
        elif arr is None:
            if self.offline:
                arr = None
            else:
                body = self._download(dataset, z, x, y)
                if body is None:
                    marker.parent.mkdir(parents=True, exist_ok=True)
                    marker.touch()
                else:
                    arr = self._decode(body)  # validate before caching
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(body)
        with self._lock:
            self._mem[key] = arr
            self.stats.tiles_used.add(key)
        return arr

    @staticmethod
    def _decode(body: bytes) -> np.ndarray:
        im = Image.open(io.BytesIO(body))
        if im.size != (TILE_SIZE, TILE_SIZE):
            raise ValueError(f"unexpected tile size {im.size}")
        return decode_dem_png(np.asarray(im.convert("RGB")))

    def used_bytes(self) -> int:
        """Total size of cached PNG files for tiles requested through this store."""
        total = 0
        for ds, z, x, y in self.stats.tiles_used:
            p = self._path(ds, z, x, y)
            if p.exists():
                total += p.stat().st_size
        return total

    def prefetch(self, dataset, z, tiles):
        tiles = [t for t in set(tiles)]
        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            list(ex.map(lambda t: self.get(dataset, z, t[0], t[1]), tiles))


# -------------------------------------------------------------------- sampling
class DemSampler:
    """Sample elevations at arbitrary lon/lat using one zoom level per call.

    Dataset policy: z >= 15 -> try 'dem5a_png' (5 m, partial coverage) and fall
    back to 'dem_png' z14 where missing; otherwise 'dem_png' (z <= 14).
    Missing data are returned as NaN, never 0 m.
    """

    def __init__(self, store: TileStore, prefer_5m=True):
        self.store = store
        self.prefer_5m = prefer_5m

    def _dataset_for(self, z):
        if z >= 15:
            return "dem5a_png" if self.prefer_5m else "dem_png", 15
        return "dem_png", min(z, 14)

    def sample(self, lon, lat, z: int, interpolate=True):
        """Elevation (m) at lon/lat arrays (any shape) using zoom z. NaN if missing."""
        lon = np.asarray(lon, dtype=np.float64)
        lat = np.asarray(lat, dtype=np.float64)
        shape = lon.shape
        dataset, zz = self._dataset_for(z)
        out = self._sample_level(dataset, zz, lon.ravel(), lat.ravel(), interpolate)
        if dataset == "dem5a_png":  # fallback to 10 m where 5 m is absent
            miss = np.isnan(out)
            if miss.any():
                out[miss] = self._sample_level("dem_png", 14, lon.ravel()[miss],
                                               lat.ravel()[miss], interpolate)
        return out.reshape(shape)

    def sample_dataset(self, dataset: str, z: int, lon, lat, interpolate=True):
        """Sample one specific dataset/zoom without fallback (for DEM comparisons)."""
        lon = np.asarray(lon, dtype=np.float64)
        lat = np.asarray(lat, dtype=np.float64)
        return self._sample_level(dataset, z, lon.ravel(), lat.ravel(), interpolate).reshape(lon.shape)

    def _sample_level(self, dataset, z, lon, lat, interpolate):
        px, py = lonlat_to_pixel(lon, lat, z)
        px -= 0.5  # pixel centres at +0.5
        py -= 0.5
        if not interpolate:
            return self._lookup(dataset, z, np.rint(px).astype(np.int64),
                                np.rint(py).astype(np.int64))
        x0 = np.floor(px).astype(np.int64)
        y0 = np.floor(py).astype(np.int64)
        fx, fy = px - x0, py - y0
        vals, wts = [], []
        for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                          (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            v = self._lookup(dataset, z, x0 + dx, y0 + dy)
            ok = ~np.isnan(v)
            vals.append(np.where(ok, v, 0.0))
            wts.append(np.where(ok, w, 0.0))
        wsum = sum(wts)
        num = sum(v * w for v, w in zip(vals, wts))
        with np.errstate(invalid="ignore", divide="ignore"):
            res = np.where(wsum > 1e-9, num / wsum, np.nan)
        return res

    def _lookup(self, dataset, z, ix, iy):
        n = 2**z
        out = np.full(ix.shape, np.nan, dtype=np.float64)
        valid = (iy >= 0) & (iy < n * TILE_SIZE)
        ixw = np.mod(ix, n * TILE_SIZE)
        tx, ty = ixw // TILE_SIZE, np.where(valid, iy, 0) // TILE_SIZE
        key = tx * n + ty
        key = np.where(valid, key, -1)
        uniq = np.unique(key[valid])
        tiles = [(int(k // n), int(k % n)) for k in uniq]
        self.store.prefetch(dataset, z, tiles)
        for (tx_, ty_), k in zip(tiles, uniq):
            arr = self.store.get(dataset, z, tx_, ty_)
            if arr is None:
                continue
            m = key == k
            out[m] = arr[iy[m] - ty_ * TILE_SIZE, ixw[m] - tx_ * TILE_SIZE]
        return out
