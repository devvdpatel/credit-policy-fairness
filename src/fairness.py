"""First-pass fair-lending screen for an approval policy.

This is a screen, not a legal determination. It looks for gaps that a compliance team would want
explained before a policy goes live:
  1. Adverse impact ratio (AIR): each group's approval rate / the highest group's rate.
  2. Calibration by group: does the model over- or under-state risk for a group?
  3. Proxy check: how well can the model's inputs predict a protected attribute?
"""

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from src import config

SCREEN_ATTRIBUTES = ["sex", "marital_status", "age_band"]
GROUP_ORDER = ["female", "male", "married", "single", "other", "unknown",
               "under 25", "25-34", "35-44", "45-61", "62+"]


def _order(table: pd.DataFrame) -> pd.DataFrame:
    rank = {g: i for i, g in enumerate(GROUP_ORDER)}
    return table.assign(_r=table["group"].map(rank)).sort_values("_r").drop(columns="_r")


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return (np.nan, np.nan)
    p = successes / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return (centre - half, centre + half)


def approval_by_group(approved, groups, attribute: str,
                      min_n: int = config.MIN_GROUP_N, screen: float = config.AIR_SCREEN) -> pd.DataFrame:
    frame = pd.DataFrame({"approved": np.asarray(approved, dtype=bool), "group": np.asarray(groups)})
    table = frame.groupby("group").agg(n=("approved", "size"), approved_n=("approved", "sum")).reset_index()
    table["approval_rate"] = table["approved_n"] / table["n"]
    table["enough_data"] = table["n"] >= min_n

    usable = table[table["enough_data"]]
    if usable.empty:
        raise ValueError(f"No {attribute} group has at least {min_n} accounts")
    ref = usable.loc[usable["approval_rate"].idxmax()]
    table["reference_group"] = ref["group"]
    table["air"] = table["approval_rate"] / ref["approval_rate"]

    p_values = []
    for row in table.itertuples():
        if row.group == ref["group"]:
            p_values.append(np.nan)
            continue
        contingency = [[row.approved_n, row.n - row.approved_n],
                       [ref["approved_n"], ref["n"] - ref["approved_n"]]]
        p_values.append(fisher_exact(contingency)[1])
    table["p_value"] = p_values

    def status(row):
        if not row.enough_data:
            return "too few to judge"
        if row.air < screen:
            return "FLAG: below screen"
        return "pass"

    table["screen_result"] = table.apply(status, axis=1)
    table.insert(0, "attribute", attribute)
    return _order(table)


def screen_policy(df: pd.DataFrame, approved, attributes=SCREEN_ATTRIBUTES, **kwargs) -> pd.DataFrame:
    return pd.concat(
        [approval_by_group(approved, df[a], a, **kwargs) for a in attributes], ignore_index=True
    )


def min_air(screen: pd.DataFrame) -> float:
    """Lowest AIR among groups with enough data."""
    return float(screen.loc[screen["enough_data"], "air"].min())


def calibration_by_group(df: pd.DataFrame, pd_scores, attributes=SCREEN_ATTRIBUTES) -> pd.DataFrame:
    frame = df[list(attributes)].copy()
    frame["pd"] = np.asarray(pd_scores, dtype=float)
    frame["defaulted"] = df["defaulted"].to_numpy()
    rows = []
    for attribute in attributes:
        g = frame.groupby(attribute).agg(n=("pd", "size"), defaults=("defaulted", "sum"),
                                         mean_pd=("pd", "mean"),
                                         actual_default_rate=("defaulted", "mean")).reset_index()
        g = g.rename(columns={attribute: "group"})
        g.insert(0, "attribute", attribute)
        rows.append(_order(g))
    out = pd.concat(rows, ignore_index=True)
    bounds = [wilson_interval(int(d), int(n)) for d, n in zip(out["defaults"], out["n"])]
    out["actual_low_95"] = [b[0] for b in bounds]
    out["actual_high_95"] = [b[1] for b in bounds]
    out["predicted_minus_actual"] = out["mean_pd"] - out["actual_default_rate"]
    out["prediction_inside_95"] = (out["mean_pd"] >= out["actual_low_95"]) & (out["mean_pd"] <= out["actual_high_95"])
    return out.drop(columns="defaults")


def proxy_check(train: pd.DataFrame, feature_cols: list[str], seed: int = config.SEED) -> pd.DataFrame:
    """How well do model inputs predict each protected attribute? (training data only)

    For each binary target: 5-fold cross-validated AUC of a gradient boosting model using all
    inputs, plus the single input with the strongest univariate AUC. AUC near 0.5 = little proxy signal.
    """
    targets = {
        "female": (train["sex"] == "female").astype(int),
        "married": (train["marital_status"] == "married").astype(int),
        "under 25": (train["age"] < 25).astype(int),
        "age 45+": (train["age"] >= 45).astype(int),
    }
    rows = []
    X = train[feature_cols]
    for name, y in targets.items():
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed)
        scores = cross_val_predict(clf, X, y, cv=5, method="predict_proba")[:, 1]
        univariate = {c: abs(roc_auc_score(y, X[c]) - 0.5) + 0.5 for c in feature_cols}
        top = max(univariate, key=univariate.get)
        rows.append({
            "protected_target": name,
            "positives": int(y.sum()),
            "auc_all_inputs": float(roc_auc_score(y, scores)),
            "strongest_single_input": top,
            "strongest_single_auc": float(univariate[top]),
        })
    return pd.DataFrame(rows)
