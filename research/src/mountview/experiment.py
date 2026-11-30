"""Experiment run records (spec 33.3): inputs, environment, timings, metrics."""
from __future__ import annotations

import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np


def environment_info():
    import pyproj
    import scipy  # noqa: F401
    return {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "numpy": np.__version__, "pyproj": pyproj.__version__,
    }


def peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024 * 1024) if sys.platform == "darwin" else r / 1024


def save_run(name: str, params: dict, stats: dict, metrics: dict | None = None,
             out_dir="results", notes: str = ""):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rec = {
        "experiment": name,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": environment_info(),
        "params": params, "stats": stats, "metrics": metrics or {},
        "peak_rss_mb": round(peak_rss_mb(), 1), "notes": notes,
    }
    path = out / f"{name}_{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}.json"
    path.write_text(json.dumps(rec, indent=2, ensure_ascii=False, default=float))
    return path, rec
