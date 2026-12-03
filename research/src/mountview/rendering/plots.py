"""Plot helpers shared by notebooks."""
from __future__ import annotations

import numpy as np

COMPASS = {0: "N", 45: "NE", 90: "E", 135: "SE", 180: "S", 225: "SW", 270: "W", 315: "NW", 360: "N"}


def hillshade(elev, cellsize_x, cellsize_y, azimuth_deg=315.0, altitude_deg=45.0, z_factor=1.0):
    """Standard Horn hillshade. NaN-safe (NaN stays NaN). Cell sizes in metres."""
    e = np.where(np.isnan(elev), np.nanmean(elev) if np.isfinite(elev).any() else 0.0, elev)
    dzdx = (np.gradient(e, axis=1) / cellsize_x) * z_factor
    dzdy = (np.gradient(e, axis=0) / cellsize_y) * z_factor
    slope = np.arctan(np.hypot(dzdx, dzdy))
    aspect = np.arctan2(dzdy, -dzdx)
    az = np.radians(360.0 - azimuth_deg + 90.0)
    alt = np.radians(altitude_deg)
    hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    hs = np.clip(hs, 0, 1)
    return np.where(np.isnan(elev), np.nan, hs)


def plot_skyline(ax, res, title=None, label=None, **kw):
    kw.setdefault("lw", 0.8)
    ax.plot(res.azimuth_deg, res.max_elev_deg, label=label, **kw)
    ax.set_xlim(0, 360)
    ax.set_xticks(list(COMPASS.keys()))
    ax.set_xticklabels([f"{COMPASS[k]}\n{k % 360}°" for k in COMPASS])
    ax.set_ylabel("max elevation angle [deg]")
    ax.grid(alpha=0.3)
    if title:
        ax.set_title(title)
    return ax


def plot_polar_skyline(ax, res):
    th = np.radians(res.azimuth_deg)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    r = np.nan_to_num(res.max_elev_deg, nan=0.0)
    ax.plot(th, r, lw=0.8)
    ax.set_title("Skyline (radius = elevation angle, deg)")
