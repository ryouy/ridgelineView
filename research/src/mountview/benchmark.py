"""Metrics and runners for terrain-resolution benchmarks (experiment 04).

All errors here are *numerical approximation errors relative to a reference
computation from the same DEM*. They are NOT accuracy against real scenery.
"""
from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from .dem.tiles import TILE_SIZE, TileStore, meters_per_pixel
from .terrain import PanoramaParams, compute_panorama

WGS84_A = 6378137.0


def zoom_for_spacing(spacing_m: float, lat: float, max_zoom=14) -> int:
    """Largest zoom whose tile pixel spacing is >= spacing_m is wasteful; pick the
    zoom with pixel spacing <= spacing_m (finest zoom not needed for coarse sampling)."""
    z = int(np.floor(np.log2(2 * np.pi * WGS84_A * np.cos(np.radians(lat)) / (TILE_SIZE * spacing_m))))
    return int(np.clip(z, 3, max_zoom))


def uniform_bands(spacing_m: float, max_distance_m: float, lat: float, zoom: int | None = None):
    """Single band with constant sampling spacing; zoom chosen from the spacing."""
    z = zoom if zoom is not None else zoom_for_spacing(spacing_m, lat, 15)
    return ((0.0, max_distance_m, float(spacing_m), z),)


# ------------------------------------------------------------------- metrics
def _circular_interp(az_src, y_src, az_dst):
    """Periodic linear interpolation of y(az) (NaN-free assumed)."""
    az_ext = np.concatenate([az_src - 360.0, az_src, az_src + 360.0])
    y_ext = np.tile(y_src, 3)
    return np.interp(az_dst, az_ext, y_ext)


def skyline_errors(ref, test):
    """Angular error stats (deg) of test skyline vs reference on the reference azimuth grid."""
    t = _circular_interp(test.azimuth_deg, np.nan_to_num(test.max_elev_deg, nan=-90.0), ref.azimuth_deg)
    finite = _circular_interp(test.azimuth_deg, np.isfinite(test.max_elev_deg).astype(float), ref.azimuth_deg)
    ok = np.isfinite(ref.max_elev_deg) & (finite > 0.999)
    err = (t - ref.max_elev_deg)
    e = err[ok]
    if e.size == 0:
        return dict(mae=np.nan, rmse=np.nan, p95=np.nan, max=np.nan, bias=np.nan, n=0), err
    a = np.abs(e)
    return dict(mae=float(a.mean()), rmse=float(np.sqrt((e**2).mean())), median=float(np.median(a)),
                p95=float(np.percentile(a, 95)), max=float(a.max()), bias=float(e.mean()), n=int(e.size)), err


def peak_metrics(ref, test, prominence_deg=0.3, window_deg=0.5):
    """Peak preservation: for each prominent local maximum of the reference skyline,
    the loss in elevation (ref - test, deg, >0 = peak clipped) within +-window_deg."""
    y = np.nan_to_num(ref.max_elev_deg, nan=-90.0)
    n = y.size
    ext = np.concatenate([y, y, y])
    idx, _ = find_peaks(ext, prominence=prominence_deg)
    idx = idx[(idx >= n) & (idx < 2 * n)] - n
    if idx.size == 0:
        return dict(n_peaks=0, mean_loss=np.nan, max_loss=np.nan, mean_az_shift=np.nan)
    t = _circular_interp(test.azimuth_deg, np.nan_to_num(test.max_elev_deg, nan=-90.0), ref.azimuth_deg)
    step = ref.azimuth_deg[1] - ref.azimuth_deg[0]
    w = max(1, int(round(window_deg / step)))
    loss, shift = [], []
    for i in idx:
        j = np.arange(i - w, i + w + 1) % n
        k = j[np.argmax(t[j])]
        loss.append(y[i] - t[k])
        d = ((ref.azimuth_deg[k] - ref.azimuth_deg[i] + 180) % 360) - 180
        shift.append(abs(d))
    loss = np.array(loss)
    return dict(n_peaks=int(idx.size), mean_loss=float(loss.mean()), max_loss=float(loss.max()),
                mean_az_shift=float(np.mean(shift)))


def error_by_distance(ref, err, edges_m):
    """Abs-error percentiles grouped by distance to the reference skyline terrain."""
    d = ref.dist_at_max_m
    rows = []
    for a, b in zip(edges_m[:-1], edges_m[1:]):
        m = (d >= a) & (d < b) & np.isfinite(err)
        if m.sum() == 0:
            rows.append(dict(d0=a, d1=b, n=0, mae=np.nan, p95=np.nan, max=np.nan))
            continue
        e = np.abs(err[m])
        rows.append(dict(d0=a, d1=b, n=int(m.sum()), mae=float(e.mean()),
                         p95=float(np.percentile(e, 95)), max=float(e.max())))
    return rows


# --------------------------------------------------------------------- runner
@dataclass
class TimedRun:
    result: object
    seconds: float            # warm-cache compute time (tiles already on disk)
    peak_mem_mb: float        # tracemalloc peak (Python+NumPy allocations)
    tile_mb: float            # size of the PNG tiles this run needs
    n_tiles: int
    cold_seconds: float       # first run, includes network fetch


def timed_panorama(params: PanoramaParams, cache_dir: str, warm: bool = True) -> TimedRun:
    """Run twice: 1st fills the disk cache (cold), 2nd is timed with a fresh in-memory store."""
    cold_store = TileStore(cache_dir=cache_dir)
    t0 = time.perf_counter()
    compute_panorama(params, cold_store)
    cold = time.perf_counter() - t0
    store = TileStore(cache_dir=cache_dir)
    tracemalloc.start()
    t0 = time.perf_counter()
    res = compute_panorama(params, store)
    sec = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return TimedRun(res, sec, peak / 1e6, store.used_bytes() / 1e6, len(store.stats.tiles_used), cold)


def dir_size_mb(path) -> float:
    from pathlib import Path
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e6
