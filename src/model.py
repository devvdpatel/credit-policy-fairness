"""Probability-of-default models and the rule baseline."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config

# Small, explainable scorecard-style input set.
LOGIT_FEATURES = [
    "log_credit_limit", "months_late_sep", "max_months_late_6m", "months_with_delay_6m",
    "utilization_sep", "avg_utilization_6m", "pay_ratio_sep", "balance_trend_6m", "no_use_sep",
]


# Inputs built from the bank's own credit limit. The proxy check (training data) ranks credit limit
# as the strongest single proxy for age under 25, so the less-discriminatory-alternative search
# removes these in two steps.
LIMIT_COLUMNS = ["credit_limit", "log_credit_limit"]
LIMIT_RATIO_COLUMNS = ["utilization_sep", "avg_utilization_6m", "balance_trend_6m"]


def candidate_specs(all_inputs: list[str]) -> dict:
    """Candidate models: name -> (kind, input columns)."""
    no_limit = [c for c in all_inputs if c not in LIMIT_COLUMNS]
    no_limit_ratio = [c for c in no_limit if c not in LIMIT_RATIO_COLUMNS]
    return {
        "Logistic regression (baseline)": ("logistic", LOGIT_FEATURES),
        "Gradient boosting, all inputs": ("gbm", all_inputs),
        "Gradient boosting, no credit limit": ("gbm", no_limit),
        "Gradient boosting, no credit limit or utilization": ("gbm", no_limit_ratio),
    }


def fit_candidate(kind: str, train: pd.DataFrame, features: list[str]):
    if kind == "logistic":
        return fit_logistic(train, features)
    if kind == "gbm":
        return fit_gbm(train, features)
    raise ValueError(f"Unknown model kind: {kind}")


def rule_approves(df: pd.DataFrame) -> np.ndarray:
    """Baseline policy: approve accounts that are not late on the September statement."""
    return (df["pay_status_sep"] <= 0).to_numpy()


def fit_logistic(train: pd.DataFrame, features=LOGIT_FEATURES):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    model.fit(train[features], train["defaulted"])
    return model


def fit_gbm(train: pd.DataFrame, features: list[str]):
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=400,
        max_leaf_nodes=15,
        min_samples_leaf=50,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=config.SEED,
    )
    model.fit(train[features], train["defaulted"])
    return model


def predict_pd(model, df: pd.DataFrame, features: list[str]) -> np.ndarray:
    return model.predict_proba(df[features])[:, 1]


def score_summary(y_true, pd_scores) -> dict:
    return {
        "auc": float(roc_auc_score(y_true, pd_scores)),
        "brier": float(brier_score_loss(y_true, pd_scores)),
        "mean_pd": float(np.mean(pd_scores)),
        "actual_default_rate": float(np.mean(y_true)),
    }


def calibration_table(y_true, pd_scores, bins: int = 10) -> pd.DataFrame:
    """Predicted vs actual default rate by PD decile."""
    frame = pd.DataFrame({"y": np.asarray(y_true), "pd": np.asarray(pd_scores)})
    frame["decile"] = pd.qcut(frame["pd"].rank(method="first"), bins, labels=False) + 1
    out = frame.groupby("decile").agg(n=("y", "size"), mean_pd=("pd", "mean"), actual=("y", "mean"))
    return out.reset_index()
