"""Skyline (sky/ground boundary) detection from photographs and the common data format."""
from .detection import (DETECTORS, BackendUnavailable, SkylineDetection, detect_canny, detect_color_otsu, detect_hsv, detect_region_dp,
                        detect_sobel_dp, detect_segformer, load_detection, save_detection, detection_from_annotation)
from .evaluation import evaluate_detection
