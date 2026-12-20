"""End-to-end checks on the real UCI file. Skipped if the file has not been downloaded."""

import json
import zipfile

import pandas as pd
import pytest

from src import config

pytestmark = pytest.mark.skipif(not config.RAW_XLS.exists(), reason="run scripts/download_data.py first")


@pytest.fixture(scope="module")
def run_outputs(tmp_path_factory):
    import run

    out = tmp_path_factory.mktemp("outputs")
    metrics = run.main(out_dir=out)
    return out, metrics


def test_row_and_default_counts_reconcile(run_outputs):
    _, m = run_outputs
    d = m["data"]
    assert (d["rows"], d["defaults"]) == (config.EXPECTED_ROWS, config.EXPECTED_DEFAULTS)
    assert d["train"] + d["valid"] + d["test"] == d["rows"]


def test_chosen_policy_met_budget_on_validation_and_holds_on_test(run_outputs):
    out, m = run_outputs
    valid = pd.read_csv(out / "candidates_validation.csv")
    chosen = valid[valid["chosen"]].iloc[0]
    assert chosen["realized_loss_rate"] <= config.LOSS_BUDGET
    # Acceptance criterion: out-of-sample loss rate within 1 point of the budget.
    assert abs(m["chosen"]["test"]["realized_loss_rate"] - config.LOSS_BUDGET) <= 0.01
    # Expected (model) and realized loss rates agree within 1 point on test.
    t = m["chosen"]["test"]
    assert abs(t["expected_loss_rate"] - t["realized_loss_rate"]) <= 0.01


def test_all_outputs_written_and_memo_has_no_missing_values(run_outputs):
    out, _ = run_outputs
    for name in ["data_quality.csv", "proxy_check_train.csv", "candidates_validation.csv",
                 "candidates_test.csv", "fair_lending_screen_test.csv", "calibration_by_group_test.csv",
                 "calibration_deciles_test.csv", "metrics.json", "approval_loss_curve.png",
                 "approval_by_group.png", "policy_memo.md"]:
        assert (out / name).exists(), name
    memo = (out / "policy_memo.md").read_text()
    assert "nan" not in memo.lower().replace("financial", "")
    json.loads((out / "metrics.json").read_text())


def test_download_script_extracts_and_verifies(tmp_path):
    from scripts import download_data

    archive = tmp_path / "uci.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.write(config.RAW_XLS, arcname="default of credit card clients.xls")
    dest = download_data.download(archive.as_uri(), tmp_path / "out.xls")
    assert download_data.check(dest) == "exact"
