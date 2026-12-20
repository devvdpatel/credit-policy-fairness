import numpy as np
import pandas as pd
import pytest

from src import fairness


def test_air_and_flag_match_hand_calculation():
    approved = [True] * 80 + [False] * 20 + [True] * 60 + [False] * 40
    groups = ["A"] * 100 + ["B"] * 100
    t = fairness.approval_by_group(approved, groups, "toy", min_n=50).set_index("group")
    assert t.loc["A", "reference_group"] == "A"
    assert t.loc["B", "air"] == pytest.approx(0.75)
    assert t.loc["B", "screen_result"] == "FLAG: below screen"
    assert t.loc["A", "screen_result"] == "pass"
    assert t.loc["B", "p_value"] < 0.01


def test_small_group_is_reported_but_never_the_reference_or_judged():
    approved = [True] * 10 + [True] * 70 + [False] * 30
    groups = ["tiny"] * 10 + ["big"] * 100
    t = fairness.approval_by_group(approved, groups, "toy", min_n=50).set_index("group")
    assert t.loc["big", "reference_group"] == "big"
    assert t.loc["tiny", "screen_result"] == "too few to judge"
    assert fairness.min_air(t.reset_index()) == pytest.approx(1.0)


def test_no_group_large_enough_raises():
    with pytest.raises(ValueError):
        fairness.approval_by_group([True, False], ["A", "B"], "toy", min_n=50)


def test_wilson_interval_known_value():
    lo, hi = fairness.wilson_interval(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-4)
    assert hi == pytest.approx(0.5962, abs=1e-4)


def test_calibration_by_group():
    df = pd.DataFrame({"sex": ["female", "female", "male", "male"],
                       "marital_status": ["single"] * 4, "age_band": ["25-34"] * 4,
                       "defaulted": [1, 0, 0, 0]})
    out = fairness.calibration_by_group(df, [0.5, 0.5, 0.1, 0.3]).set_index(["attribute", "group"])
    assert out.loc[("sex", "female"), "mean_pd"] == pytest.approx(0.5)
    assert out.loc[("sex", "female"), "actual_default_rate"] == pytest.approx(0.5)
    assert out.loc[("sex", "male"), "predicted_minus_actual"] == pytest.approx(0.2)


def test_proxy_check_detects_a_planted_proxy_and_not_noise():
    rng = np.random.default_rng(3)
    n = 3_000
    age = rng.integers(20, 70, n)
    df = pd.DataFrame({
        "age": age,
        "sex": rng.choice(["female", "male"], n),
        "marital_status": rng.choice(["married", "single"], n),
        "planted_age_proxy": age + rng.normal(0, 2, n),
        "noise": rng.normal(size=n),
    })
    out = fairness.proxy_check(df, ["planted_age_proxy", "noise"]).set_index("protected_target")
    assert out.loc["under 25", "auc_all_inputs"] > 0.9
    assert out.loc["under 25", "strongest_single_input"] == "planted_age_proxy"
    assert out.loc["female", "auc_all_inputs"] < 0.6
