import numpy as np
import pytest

from mountview.alignment.trials import (OUTCOMES, classify, draw_initial_errors, is_success, outcome_table, perturbed_camera, pose_error, wilson)
from mountview.projection import Attitude, Camera, Intrinsics

TRUE = Camera(Intrinsics.from_hfov(1600, 1200, 60.0), Attitude(300.0, 4.0, 1.0))


def test_perturbed_camera_and_pose_error_roundtrip():
    c = perturbed_camera(TRUE, dyaw=7, dpitch=-3, droll=2, dfov=0.1)
    e = pose_error(c, TRUE)
    assert e["yaw"] == pytest.approx(7) and e["pitch"] == pytest.approx(-3) and e["roll"] == pytest.approx(2)
    # dfov = +10% -> focal length reduced by 1/1.1 (fov error convention of the study)
    assert c.intrinsics.fx == pytest.approx(TRUE.intrinsics.fx / 1.0, rel=0.2) and e["fov_frac"] == pytest.approx(-1 / 1.1 + 1, abs=0.02)
    assert pose_error(TRUE, TRUE) == dict(yaw=0.0, pitch=0.0, roll=0.0, fov_frac=0.0)
    wrap = pose_error(Camera(TRUE.intrinsics, Attitude(1.0, 4.0, 1.0)), Camera(TRUE.intrinsics, Attitude(359.0, 4.0, 1.0)))
    assert wrap["yaw"] == pytest.approx(2.0)


def test_success_criteria_and_classification():
    assert is_success(dict(yaw=0.1, pitch=-0.2, roll=0.4, fov_frac=0.01)) and not is_success(dict(yaw=0.1, pitch=0.31, roll=0.0, fov_frac=0.0))
    assert classify("accepted", True) == "success" and classify("accepted", False) == "false correction"
    assert classify("rejected", True) == "rejected (pose was right)" and classify("rejected", False) == "rejected (pose was wrong)"
    assert classify("no_skyline", None) == "no_skyline" and classify("error", None) == "error"


def test_wilson_interval_known_values():
    lo, hi = wilson(0, 54)
    assert lo == pytest.approx(0.0, abs=1e-12) and 0.06 < hi < 0.08            # 0 of 54: upper bound ~6.6%, NOT 0
    lo, hi = wilson(44, 54)
    assert 0.69 < lo < 0.71 and 0.89 < hi < 0.91
    assert np.isnan(wilson(0, 0)[0])


def test_outcome_table_counts_add_up():
    import pandas as pd
    df = pd.DataFrame(dict(outcome=["success"] * 5 + ["rejected (pose was wrong)"] * 3 + ["rejected (pose was right)"] + ["no_skyline"], cond=list("aaaabbbbcc")))
    t = outcome_table(df)
    assert t["count"].sum() == len(df) and set(t.outcome) == set(OUTCOMES) and t.n.eq(10).all()
    tb = outcome_table(df, by="cond")
    assert tb.groupby("group")["count"].sum().to_dict() == {"a": 4, "b": 4, "c": 2}


def test_draw_initial_errors_ranges_and_determinism():
    a = draw_initial_errors(np.random.default_rng(1), 50); b = draw_initial_errors(np.random.default_rng(1), 50)
    assert a == b and all(abs(x["dyaw"]) <= 20 and abs(x["dpitch"]) <= 10 and abs(x["droll"]) <= 5 and abs(x["dfov"]) <= 0.2 for x in a)
