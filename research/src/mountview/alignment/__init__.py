"""Skyline matching, alignment and confidence (docs/ALIGNMENT.md)."""
from .alignment import AlignConfig, AlignResult, align
from .confidence import estimate_confidence
from .skyline_matching import SkylineModel, Points, detection_points, residuals_px
