import numpy as np
import pandas as pd
import pytest

from src import policy


def toy():
    return np.array([0.1, 0.2, 0.3, 0.4]), np.array([0, 0, 1, 1]), np.array([100.0, 100, 100, 100])


def test_curve_matches_hand_calculation():
    s, y, e = toy()
    curve = policy.approval_loss_curve(s, y, e)
    assert curve.approval_rate.tolist() == [0.25, 0.5, 0.75, 1.0]
    assert curve.realized_loss_rate.tolist() == pytest.approx([0, 0, 1 / 3, 0.5])
    assert curve.expected_loss_rate.tolist() == pytest.approx([0.1, 0.15, 0.2, 0.25])
    assert curve.bad_rate.tolist() == pytest.approx([0, 0, 1 / 3, 0.5])


def test_curve_order_does_not_depend_on_input_order():
    s, y, e = toy()
    idx = [2, 0, 3, 1]
    pd.testing.assert_frame_equal(policy.approval_loss_curve(s, y, e),
                                  policy.approval_loss_curve(s[idx], y[idx], e[idx]))


def test_tied_scores_are_approved_together():
    curve = policy.approval_loss_curve([0.2, 0.2, 0.5], [0, 1, 0], [10, 10, 10])
    assert curve.approval_rate.tolist() == pytest.approx([2 / 3, 1.0])
    assert curve.realized_loss_rate.iloc[0] == pytest.approx(0.5)


def test_zero_exposure_does_not_divide_by_zero():
    curve = policy.approval_loss_curve([0.1, 0.2], [1, 0], [0, 0])
    assert curve.realized_loss_rate.tolist() == [0, 0]


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        policy.approval_loss_curve([0.1, 0.2], [0], [1, 1])
    with pytest.raises(ValueError):
        policy.approval_loss_curve([0.1], [0], [-5])
    with pytest.raises(ValueError):
        policy.approval_loss_curve([], [], [])


def test_select_cutoff_respects_budget():
    curve = policy.approval_loss_curve(*toy())
    assert policy.select_cutoff(curve, 0.30) == 0.2
    assert policy.select_cutoff(curve, 0.50) == 0.4
    with pytest.raises(ValueError):
        policy.select_cutoff(policy.approval_loss_curve([0.1], [1], [10]), 0.5)


def test_policy_metrics_agree_with_curve():
    s, y, e = toy()
    m = policy.policy_metrics(s <= 0.3, y, e, s)
    assert m["approval_rate"] == 0.75
    assert m["realized_loss_rate"] == pytest.approx(1 / 3)
    assert m["expected_loss_rate"] == pytest.approx(0.2)


def test_approve_lowest_approves_exact_count():
    approved = policy.approve_lowest([0.5, 0.1, 0.3, 0.2], 2)
    assert approved.tolist() == [False, True, False, True]
    with pytest.raises(ValueError):
        policy.approve_lowest([0.1], 2)


def candidates(rows):
    return pd.DataFrame(rows, columns=["name", "within_budget", "approval_rate", "min_air"])


def test_choose_policy_prefers_fairer_candidate_within_tolerance():
    c = candidates([("A", True, 0.600, 0.60), ("B", True, 0.595, 0.75)])
    assert policy.choose_policy(c, 0.01) == "B"


def test_choose_policy_keeps_best_approval_when_fairer_one_costs_too_much():
    c = candidates([("A", True, 0.600, 0.60), ("B", True, 0.570, 0.90)])
    assert policy.choose_policy(c, 0.01) == "A"


def test_choose_policy_ignores_over_budget_candidates():
    c = candidates([("A", False, 0.700, 0.95), ("B", True, 0.550, 0.70)])
    assert policy.choose_policy(c, 0.01) == "B"
    with pytest.raises(ValueError):
        policy.choose_policy(candidates([("A", False, 0.7, 0.9)]), 0.01)
