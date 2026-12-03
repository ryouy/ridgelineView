"""Ensemble (perturbation-robust) line-of-sight classification.

The plain ``line_of_sight`` decides with a single sight line aimed at the nominal summit. Near the threshold the answer
depends on things the data cannot pin down: the summit's horizontal position (DB coordinates are rounded / ~tens of m),
its elevation (nominal vs. the DEM), and the DEM's own vertical error (already inside ``tol_m``). This wrapper re-runs
the test for small perturbations of the summit and only keeps a hard verdict when ALL runs agree; otherwise the peak is
``undetermined``. It never moves a peak from visible/occluded to the opposite class: disagreement becomes 'undetermined'.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..geodesy import geodesic_direct
from .los import NO_DATA, OCCLUDED, UNDETERMINED, VISIBLE, LosResult, line_of_sight


@dataclass
class RobustLos:
    base: LosResult
    status: str                              # ensemble verdict
    statuses: dict = field(default_factory=dict)   # perturbation name -> status
    confidence: float = 0.0

    @property
    def changed(self):
        return self.status != self.base.status


def line_of_sight_robust(sampler, lat0, lon0, h0, peak_lat, peak_lon, peak_elev_m, *, pos_sigma_m: float = 30.0,
                         elev_sigma_m: float = 5.0, **kw) -> RobustLos:
    base = line_of_sight(sampler, lat0, lon0, h0, peak_lat, peak_lon, peak_elev_m, **kw)
    az = base.azimuth_deg
    runs = {"nominal": base.status}
    for name, sgn in (("cross_left", -1.0), ("cross_right", +1.0)):
        la, lo = geodesic_direct(peak_lat, peak_lon, (az + 90.0 * sgn) % 360.0, pos_sigma_m)
        runs[name] = line_of_sight(sampler, lat0, lon0, h0, float(la), float(lo), peak_elev_m, **kw).status
    for name, de in (("elev_minus", -elev_sigma_m), ("elev_plus", +elev_sigma_m)):
        runs[name] = line_of_sight(sampler, lat0, lon0, h0, peak_lat, peak_lon, peak_elev_m + de, **kw).status
    s = set(runs.values())
    if s == {OCCLUDED}:
        status, conf = OCCLUDED, base.confidence
    elif s == {VISIBLE}:
        status, conf = VISIBLE, base.confidence
    elif s == {NO_DATA}:
        status, conf = NO_DATA, 0.0
    else:
        status, conf = UNDETERMINED, 0.25
    return RobustLos(base, status, runs, float(conf))
