"""Per-photo evaluation record for real-photo validation.

One JSON per photo (+ one summary row for cross-photo CSV). It keeps apart:
    exif        values read from the file (with their source)
    estimated   values derived from other metadata (e.g. 35 mm-equivalent -> field of view)
    user        values typed in by the person
    parameters  initial / optimiser result / applied-automatic / manual-final camera parameters
and it states explicitly whether HUMAN GROUND TRUTH existed. Without an annotation, matching residuals are reported as
"fit residuals" and the record says they are NOT recognition accuracy (they can be small while the pose is wrong).
"""
from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1


def camera_params(cam) -> dict | None:
    if cam is None:
        return None
    K, a = cam.intrinsics, cam.attitude
    d = {} if cam.distortion is None else {k: v for k, v in cam.distortion.to_dict().items() if k != "kind"}
    return dict(yaw_deg=a.yaw_deg % 360.0, pitch_deg=a.pitch_deg, roll_deg=a.roll_deg, hfov_deg=K.hfov_deg, vfov_deg=K.vfov_deg, focal_35mm_equiv=K.focal_35mm_equiv(),
                fx=K.fx, fy=K.fy, cx=K.cx, cy=K.cy, image_width=K.image_width, image_height=K.image_height, distortion=d or None)


def image_digest(image) -> str:
    """SHA-256 of the pixel data: identifies the photo without storing it."""
    a = np.asarray(image)
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


def errors_vs_annotation(cameras: dict, az_deg, el_deg, annotation, *, dh_m: dict | None = None) -> dict:
    """Skyline error (px and deg) of each named camera against a HUMAN annotation (columns excluded by the annotator are not scored)."""
    from ..alignment.errors import skyline_errors
    from ..evaluation.annotations import skyline_to_columns
    out = {}
    for name, cam in cameras.items():
        if cam is None:
            continue
        gt = skyline_to_columns(annotation, cam.intrinsics.image_width)
        m = skyline_errors(cam, az_deg, el_deg, gt)
        out[name] = dict(n_evaluated=m["n_evaluated"], coverage=m["coverage"], px={k: _f(v) for k, v in m["px"].items()}, deg={k: _f(v) for k, v in m["deg"].items()})
    return out


def _f(v):
    return None if v is None or (isinstance(v, float) and not np.isfinite(v)) else (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)


def build_photo_report(*, photo_id, image, exif_values: dict, exif_sources: dict, user_specified: dict, estimated_info: list,
                       cam_initial, alignment, cam_manual=None, seconds: dict | None = None, observer=None, observer_source=None,
                       annotation_errors: dict | None = None, dem_gaps=None, near_field=None, extra: dict | None = None) -> dict:
    """alignment: a PhotoAlignment (photo_alignment.auto_align result)."""
    det = alignment.detection
    res = alignment.result
    conf = alignment.confidence
    details = (conf or {}).get("details", {})
    n_valid = int(det.valid.sum()) if det is not None else 0
    rep = dict(
        schema_version=SCHEMA_VERSION, created=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        photo=dict(photo_id=photo_id, image_sha256_16=image_digest(image), size=list(image.size), note="pixels are not stored in this record"),
        observer=dict(lat=None if observer is None else observer[0], lon=None if observer is None else observer[1], source=observer_source),
        exif=dict(values=exif_values, sources=exif_sources),
        estimated=estimated_info,                       # [(parameter, value, source/note)] derived, not measured
        user_specified=user_specified,
        parameters=dict(initial=camera_params(cam_initial), optimiser_result=camera_params(alignment.estimated_camera),
                        applied_automatic=camera_params(alignment.camera if alignment.accepted else None), manual_final=camera_params(cam_manual)),
        detection=dict(method=None if det is None else det.method, detection_rate=None if det is None else float(det.coverage), valid_columns=n_valid, columns=None if det is None else int(det.width),
                       mean_confidence=None if det is None or n_valid == 0 else float(det.confidence[det.valid].mean())),
        matching=dict(n_points=None if res is None else int(res.n_points), final_cost_cauchy=None if res is None else float(res.cost), inlier_share=details.get("inlier_frac"),
                      rms_inlier_px=_f(details.get("rms_inlier_px")), second_best_inlier_ratio=_f(details.get("second_best_inlier_ratio")),
                      formal_param_std=None if res is None else {k: _f(v) for k, v in res.param_std.items()}, n_candidates=None if res is None else len(res.candidates),
                      note="fit residuals of the optimiser; NOT recognition accuracy"),
        confidence=None if conf is None else dict(overall=float(conf["overall"]), components={k: float(v) for k, v in conf["components"].items()}),
        decision=dict(status=alignment.status, accepted=bool(alignment.accepted), reasons=list(alignment.reasons)),
        timing_seconds=seconds or alignment.seconds,
        dem=dict(gaps=dem_gaps or [], near_field_down_weighted_segments=near_field or []),
        accuracy=dict(ground_truth_available=annotation_errors is not None, vs_human_annotation=annotation_errors,
                      note=("errors are measured against a HUMAN-drawn skyline" if annotation_errors is not None else
                            "NO human annotation: accuracy of the overlay is UNKNOWN. Fit residuals above do not measure recognition accuracy.")),
        environment=dict(python=platform.python_version(), platform=platform.platform()),
        extra=extra or {})
    return rep


def save_report(rep: dict, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float))
    return path


def summary_row(rep: dict) -> dict:
    """Flat row for a cross-photo CSV."""
    p, d, m, c = rep["parameters"], rep["detection"], rep["matching"], rep.get("confidence") or {}
    acc = (rep["accuracy"].get("vs_human_annotation") or {})
    after = acc.get("auto_after") or acc.get("manual") or {}
    return dict(photo_id=rep["photo"]["photo_id"], status=rep["decision"]["status"], accepted=rep["decision"]["accepted"], confidence=c.get("overall"), detection_rate=d["detection_rate"],
                inlier_share=m["inlier_share"], rms_inlier_px=m["rms_inlier_px"], align_seconds=(rep["timing_seconds"] or {}).get("align"),
                yaw_init=(p["initial"] or {}).get("yaw_deg"), yaw_opt=(p["optimiser_result"] or {}).get("yaw_deg"), hfov_init=(p["initial"] or {}).get("hfov_deg"), hfov_opt=(p["optimiser_result"] or {}).get("hfov_deg"),
                ground_truth=rep["accuracy"]["ground_truth_available"], p95_px_vs_annotation=(after.get("px") or {}).get("p95"), reasons="; ".join(rep["decision"]["reasons"])[:200])
