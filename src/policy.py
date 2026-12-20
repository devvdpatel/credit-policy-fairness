"""Approval-rate vs loss-rate curve and cutoff selection.

Policy: approve an account when its predicted probability of default (PD) is at or below a cutoff.
Loss rate = defaulted balance / approved balance (exposure = September balance, floored at 0).
"Expected" uses model PDs (sum of PD x exposure); "realized" uses the actual default flags.
No loss-given-default assumption is applied, so loss rates are defaulted-balance rates.
"""

import numpy as np
import pandas as pd


def _safe_rate(numerator, denominator):
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    out = np.zeros_like(numerator)
    np.divide(numerator, denominator, out=out, where=denominator > 0)
    return out


def approval_loss_curve(pd_scores, defaulted, exposure) -> pd.DataFrame:
    """One row per distinct cutoff, approving the lowest-PD accounts first."""
    pd_scores = np.asarray(pd_scores, dtype=float)
    defaulted = np.asarray(defaulted, dtype=float)
    exposure = np.asarray(exposure, dtype=float)
    if not (len(pd_scores) == len(defaulted) == len(exposure)) or len(pd_scores) == 0:
        raise ValueError("pd_scores, defaulted and exposure must be non-empty and the same length")
    if np.any(exposure < 0):
        raise ValueError("exposure must be non-negative")

    order = np.argsort(pd_scores, kind="mergesort")
    s, y, e = pd_scores[order], defaulted[order], exposure[order]
    approved_n = np.arange(1, len(s) + 1)
    approved_exposure = np.cumsum(e)
    curve = pd.DataFrame({
        "cutoff": s,
        "approved_n": approved_n,
        "approval_rate": approved_n / len(s),
        "approved_exposure": approved_exposure,
        "realized_loss_rate": _safe_rate(np.cumsum(y * e), approved_exposure),
        "expected_loss_rate": _safe_rate(np.cumsum(s * e), approved_exposure),
        "bad_rate": np.cumsum(y) / approved_n,
    })
    # Accounts with tied PDs are approved together, so keep the last row for each cutoff.
    return curve.drop_duplicates("cutoff", keep="last").reset_index(drop=True)


def select_cutoff(curve: pd.DataFrame, loss_budget: float, column: str = "realized_loss_rate") -> float:
    """Highest-approval cutoff whose loss rate is within budget."""
    eligible = curve[curve[column] <= loss_budget]
    if eligible.empty:
        raise ValueError(f"No cutoff keeps {column} at or below {loss_budget:.1%}")
    return float(eligible.loc[eligible["approval_rate"].idxmax(), "cutoff"])


def policy_metrics(approved, defaulted, exposure, pd_scores=None) -> dict:
    approved = np.asarray(approved, dtype=bool)
    defaulted = np.asarray(defaulted, dtype=float)
    exposure = np.asarray(exposure, dtype=float)
    approved_exposure = exposure[approved].sum()
    out = {
        "approval_rate": float(approved.mean()),
        "approved_n": int(approved.sum()),
        "realized_loss_rate": float(_safe_rate((defaulted * exposure)[approved].sum(), approved_exposure)),
        "bad_rate": float(defaulted[approved].mean()) if approved.any() else 0.0,
    }
    if pd_scores is not None:
        pd_scores = np.asarray(pd_scores, dtype=float)
        out["expected_loss_rate"] = float(
            _safe_rate((pd_scores * exposure)[approved].sum(), approved_exposure)
        )
    return out


def choose_policy(candidates: pd.DataFrame, tolerance: float) -> str:
    """Pick a candidate from validation results.

    candidates needs columns: name, within_budget, approval_rate, min_air.
    Rule: among candidates within budget, start from the highest approval rate. A candidate whose
    approval rate is within `tolerance` of that one and whose minimum AIR is higher wins
    (a less discriminatory alternative that costs little approval).
    """
    eligible = candidates[candidates["within_budget"]]
    if eligible.empty:
        raise ValueError("No candidate meets the loss budget on validation")
    best_rate = eligible["approval_rate"].max()
    close = eligible[eligible["approval_rate"] >= best_rate - tolerance]
    winner = close.sort_values(["min_air", "approval_rate"], ascending=False).iloc[0]
    return str(winner["name"])


def approve_lowest(pd_scores, n_approved: int) -> np.ndarray:
    """Approve exactly the n lowest-PD accounts (to compare with another policy at the same volume)."""
    pd_scores = np.asarray(pd_scores, dtype=float)
    if not 0 <= n_approved <= len(pd_scores):
        raise ValueError("n_approved must be between 0 and the number of accounts")
    approved = np.zeros(len(pd_scores), dtype=bool)
    approved[np.argsort(pd_scores, kind="mergesort")[:n_approved]] = True
    return approved
