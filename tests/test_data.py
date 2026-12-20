import numpy as np
import pandas as pd
import pytest

from src import data, model


def test_valid_input_builds_features(toy_raw):
    features, quality = data.build_features(toy_raw)
    assert len(features) == len(toy_raw)
    assert (quality.loc[quality.severity == "error", "failing_rows"] == 0).all()


def test_engineered_values_match_hand_calculation(toy_raw):
    features, _ = data.build_features(toy_raw)
    row = features.loc[features.account_id == 1].iloc[0]
    assert row.months_late_sep == 2
    assert row.max_months_late_6m == 3
    assert row.months_with_delay_6m == 2
    assert row.utilization_sep == pytest.approx(0.5)
    assert row.avg_utilization_6m == pytest.approx(170_000 / 6 / 100_000)
    assert row.pay_ratio_sep == pytest.approx(10_000 / 40_000)
    assert row.balance_trend_6m == pytest.approx((50_000 - 20_000) / 100_000)
    assert row.exposure == 50_000


def test_negative_bill_gives_zero_exposure_and_a_warning(toy_raw):
    toy_raw.loc[3, "BILL_AMT1"] = -500
    features, quality = data.build_features(toy_raw)
    assert features.loc[features.account_id == 4, "exposure"].iloc[0] == 0
    warn = quality.set_index("rule").loc["negative September bill (credit balance)", "failing_rows"]
    assert warn == 1


def test_undocumented_codes_and_duplicates_are_warnings_not_errors(toy_raw):
    toy_raw.loc[1, "EDUCATION"] = 5
    toy_raw.loc[2, "MARRIAGE"] = 0
    dup = toy_raw.iloc[[4]].copy()
    dup["ID"] = 999
    toy_raw = pd.concat([toy_raw, dup], ignore_index=True)
    features, quality = data.build_features(toy_raw)
    q = quality.set_index("rule")["failing_rows"]
    assert q["education code not documented (0, 5, 6)"] == 1
    assert q["marital code not documented (0)"] == 1
    assert q["rows identical apart from account_id"] == 1
    assert features.loc[features.account_id == 3, "marital_status"].iloc[0] == "unknown"


@pytest.mark.parametrize("column, value, rule", [
    ("SEX", 3, "sex code"),
    ("AGE", 15, "age outside"),
    ("LIMIT_BAL", 0, "credit limit"),
    ("PAY_3", 11, "repayment status outside"),
    ("default payment next month", 2, "default flag"),
])
def test_hard_rule_failures_raise(toy_raw, column, value, rule):
    toy_raw.loc[5, column] = value
    with pytest.raises(data.DataQualityError, match=rule):
        data.build_features(toy_raw)


def test_duplicate_id_raises(toy_raw):
    toy_raw.loc[6, "ID"] = toy_raw.loc[7, "ID"]
    with pytest.raises(data.DataQualityError, match="duplicate account_id"):
        data.build_features(toy_raw)


def test_missing_value_raises(toy_raw):
    toy_raw["BILL_AMT3"] = toy_raw["BILL_AMT3"].astype(float)
    toy_raw.loc[2, "BILL_AMT3"] = np.nan
    with pytest.raises(data.DataQualityError, match="missing value"):
        data.build_features(toy_raw)


def test_missing_column_raises(toy_raw):
    with pytest.raises(data.DataQualityError, match="missing columns"):
        data.build_features(toy_raw.drop(columns=["PAY_AMT6"]))


def test_missing_file_gives_download_hint(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data.py"):
        data.read_raw(tmp_path / "nope.xls")


def test_model_inputs_exclude_target_ids_and_protected_attributes(toy_raw):
    features, _ = data.build_features(toy_raw)
    inputs = data.model_columns(features)
    forbidden = {"account_id", "defaulted", "sex", "marital_status", "age", "age_band", "exposure"}
    assert not forbidden & set(inputs)
    for _, (_, cols) in model.candidate_specs(inputs).items():
        assert not forbidden & set(cols)
        assert set(cols) <= set(inputs)


def test_split_is_disjoint_complete_and_stratified():
    rng = np.random.default_rng(1)
    n = 5_000
    frame = pd.DataFrame({"account_id": np.arange(n), "defaulted": (rng.random(n) < 0.22).astype(int)})
    train, valid, test = data.split(frame)
    assert (len(train), len(valid), len(test)) == (3_000, 1_000, 1_000)
    ids = [set(x.account_id) for x in (train, valid, test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    rates = [x.defaulted.mean() for x in (train, valid, test)]
    assert max(rates) - min(rates) < 0.002
