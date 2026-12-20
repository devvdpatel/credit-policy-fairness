"""Run the whole workflow: data checks -> models -> cutoff -> fair-lending screen -> memo.

Usage:  python run.py            (writes everything to outputs/)
"""

import json
import sys
import warnings
from pathlib import Path

import pandas as pd

from src import config, data, fairness, model, policy, report


def evaluate(pd_scores, df, cutoff):
    approved = pd_scores <= cutoff
    out = policy.policy_metrics(approved, df["defaulted"], df["exposure"], pd_scores)
    screen = fairness.screen_policy(df, approved)
    out["min_air"] = fairness.min_air(screen)
    out["auc"] = model.score_summary(df["defaulted"], pd_scores)["auc"]
    return out, approved, screen


def main(raw_path: Path = config.RAW_XLS, out_dir: Path = config.OUTPUT_DIR) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load, check, build features (DuckDB SQL).
    features, quality = data.build_features(data.read_raw(raw_path))
    quality.to_csv(out_dir / "data_quality.csv", index=False)
    n_rows, n_defaults = len(features), int(features["defaulted"].sum())
    if (n_rows, n_defaults) != (config.EXPECTED_ROWS, config.EXPECTED_DEFAULTS):
        warnings.warn(f"Data differs from the documented UCI file: {n_rows} rows, {n_defaults} defaults")

    # 2. Split. Test is touched once, at the end.
    train, valid, test = data.split(features)
    assert len(train) + len(valid) + len(test) == n_rows
    inputs = data.model_columns(features)

    # 3. Proxy check on training data.
    proxy = fairness.proxy_check(train, inputs)
    proxy.to_csv(out_dir / "proxy_check_train.csv", index=False)
    under25 = proxy.set_index("protected_target").loc["under 25"]
    if under25["strongest_single_input"] not in model.LIMIT_COLUMNS:
        warnings.warn("Credit limit is no longer the strongest proxy; revisit the candidate list")

    # 4. Fit candidates on train, set each cutoff on validation.
    specs = model.candidate_specs(inputs)
    fitted, valid_rows = {}, []
    for name, (kind, cols) in specs.items():
        fitted[name] = model.fit_candidate(kind, train, cols)
        p_valid = model.predict_pd(fitted[name], valid, cols)
        curve = policy.approval_loss_curve(p_valid, valid["defaulted"], valid["exposure"])
        cutoff = policy.select_cutoff(curve, config.LOSS_BUDGET)
        metrics, _, _ = evaluate(p_valid, valid, cutoff)
        valid_rows.append({"name": name, "inputs": len(cols), "cutoff": round(cutoff, 4),
                           "within_budget": metrics["realized_loss_rate"] <= config.LOSS_BUDGET,
                           **{k: metrics[k] for k in ("auc", "approval_rate", "realized_loss_rate", "min_air")}})
    candidates_valid = pd.DataFrame(valid_rows)
    chosen_name = policy.choose_policy(candidates_valid, config.LDA_APPROVAL_TOLERANCE)
    candidates_valid["chosen"] = candidates_valid["name"] == chosen_name
    candidates_valid.to_csv(out_dir / "candidates_validation.csv", index=False)

    # 5. Test set: every candidate at its validation cutoff (reported, not used to choose).
    test_rows, curves, test_pd = [], {}, {}
    for row in candidates_valid.itertuples():
        cols = specs[row.name][1]
        test_pd[row.name] = model.predict_pd(fitted[row.name], test, cols)
        metrics, _, _ = evaluate(test_pd[row.name], test, row.cutoff)
        test_rows.append({"name": row.name, **{k: metrics[k] for k in (
            "auc", "approval_rate", "realized_loss_rate", "expected_loss_rate", "min_air")}})
        curves[row.name] = policy.approval_loss_curve(test_pd[row.name], test["defaulted"], test["exposure"])
    candidates_test = pd.DataFrame(test_rows)
    candidates_test.to_csv(out_dir / "candidates_test.csv", index=False)

    chosen_cutoff = float(candidates_valid.loc[candidates_valid["chosen"], "cutoff"].iloc[0])
    p_test = test_pd[chosen_name]
    chosen_test, approved, screen = evaluate(p_test, test, chosen_cutoff)
    screen.to_csv(out_dir / "fair_lending_screen_test.csv", index=False)
    calibration = fairness.calibration_by_group(test, p_test)
    calibration.to_csv(out_dir / "calibration_by_group_test.csv", index=False)
    model.calibration_table(test["defaulted"], p_test).to_csv(out_dir / "calibration_deciles_test.csv", index=False)

    # 6. Rule baseline on test, and the model at the rule's approval rate.
    rule_approved = model.rule_approves(test)
    rule = policy.policy_metrics(rule_approved, test["defaulted"], test["exposure"])
    matched = policy.policy_metrics(policy.approve_lowest(p_test, rule["approved_n"]),
                                    test["defaulted"], test["exposure"])
    rule["model_loss_at_rule_approval"] = matched["realized_loss_rate"]

    under25_cal = calibration[(calibration.attribute == "age_band") & (calibration.group == "under 25")].iloc[0]
    all_inputs_test = candidates_test.set_index("name").loc["Gradient boosting, all inputs"]
    metrics = {
        "data": {"rows": n_rows, "defaults": n_defaults, "train": len(train), "valid": len(valid), "test": len(test)},
        "loss_budget": config.LOSS_BUDGET,
        "lda_tolerance": config.LDA_APPROVAL_TOLERANCE,
        "min_group_n": config.MIN_GROUP_N,
        "chosen": {"label": chosen_name, "cutoff": chosen_cutoff, "test": chosen_test},
        "rule": rule,
        "proxy_under25_limit_auc": float(under25["strongest_single_auc"]),
        "under25_actual_default_test": float(under25_cal["actual_default_rate"]),
        "under25_mean_pd_test": float(under25_cal["mean_pd"]),
        "under25_actual_95": [float(under25_cal["actual_low_95"]), float(under25_cal["actual_high_95"])],
        "under25_prediction_inside_95": bool(under25_cal["prediction_inside_95"]),
        "overall_default_test": float(test["defaulted"].mean()),
        "all_inputs_test": {k: float(all_inputs_test[k]) for k in ("auc", "approval_rate", "realized_loss_rate", "min_air")},
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # 7. Figures and memo.
    order = [chosen_name] + [n for n in ("Gradient boosting, all inputs", "Logistic regression (baseline)")
                             if n != chosen_name]
    report.plot_approval_loss({n: curves[n] for n in order}, config.LOSS_BUDGET, chosen_test, rule,
                              out_dir / "approval_loss_curve.png")
    report.plot_group_approval(screen, out_dir / "approval_by_group.png", config.AIR_SCREEN)
    report.write_memo(metrics, candidates_valid, candidates_test, screen, calibration, proxy,
                      out_dir / "policy_memo.md")
    return metrics


if __name__ == "__main__":
    try:
        result = main()
    except (FileNotFoundError, data.DataQualityError) as err:
        sys.exit(f"Error: {err}")
    t = result["chosen"]["test"]
    print(f"Chosen: {result['chosen']['label']} (PD cutoff {result['chosen']['cutoff']:.3f})")
    print(f"Test: {t['approval_rate']:.1%} approved, {t['realized_loss_rate']:.1%} defaulted balance "
          f"(budget {result['loss_budget']:.0%}), min AIR {t['min_air']:.2f}")
    print(f"Outputs written to {config.OUTPUT_DIR}")
