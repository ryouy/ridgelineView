import numpy as np
import pytest
from mountview.benchmark import (skyline_errors, peak_metrics, error_by_distance,
                                 zoom_for_spacing, uniform_bands)
from mountview.terrain.panorama import PanoramaResult


def mk(az, el, dist=None):
    n = az.size
    return PanoramaResult(az, el, dist if dist is not None else np.full(n, 1000.0),
                          np.zeros(n), np.zeros(n), 0.0, 0.0)


def test_identical_skylines_zero_error():
    az = np.arange(0, 360, 0.1); el = np.sin(np.radians(az * 3))
    s, err = skyline_errors(mk(az, el), mk(az, el))
    assert s["mae"] == 0 and s["max"] == 0


def test_constant_offset_error_and_resolution_independence():
    az = np.arange(0, 360, 0.1); el = np.sin(np.radians(az * 2))
    azc = np.arange(0, 360, 0.5)
    s, _ = skyline_errors(mk(az, el), mk(azc, np.sin(np.radians(azc * 2)) + 0.05))
    assert s["mae"] == pytest.approx(0.05, abs=0.01) and s["bias"] > 0


def test_peak_loss_detected():
    az = np.arange(0, 360, 0.1)
    el = np.where(np.abs(az - 100) < 0.2, 3.0, 1.0)      # narrow 3 deg spike
    flat = np.full_like(el, 1.0)                           # spike missed
    p = peak_metrics(mk(az, el), mk(az, flat))
    assert p["n_peaks"] >= 1 and p["max_loss"] == pytest.approx(2.0, abs=1e-6)


def test_wraparound_peak_at_0():
    az = np.arange(0, 360, 0.1)
    el = np.where((az < 0.2) | (az > 359.9), 3.0, 1.0)
    p = peak_metrics(mk(az, el), mk(az, el))
    assert p["n_peaks"] >= 1 and p["max_loss"] == 0


def test_error_by_distance_bins():
    az = np.arange(0, 10, 1.0); d = np.array([500, 500, 5000, 5000, 5000, 20000, 20000, 20000, 20000, 20000.0])
    err = np.array([.1, .1, .2, .2, .2, .3, .3, .3, .3, .3])
    rows = error_by_distance(mk(az, az * 0, d), err, [0, 1000, 10000, 100000])
    assert [r["n"] for r in rows] == [2, 3, 5] and rows[2]["mae"] == pytest.approx(0.3)


def test_zoom_for_spacing_monotonic():
    zs = [zoom_for_spacing(s, 37.5) for s in (10, 25, 50, 100, 250, 500)]
    assert zs == sorted(zs, reverse=True) and zs[0] <= 14
    assert uniform_bands(25, 20000, 37.5)[0][1] == 20000
