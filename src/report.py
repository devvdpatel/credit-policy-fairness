"""Figures and the one-page policy memo."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894"]  # fixed order: blue, orange, aqua
CRITICAL = "#dc3c3d"


def _style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9)


def plot_approval_loss(curves: dict, budget: float, chosen_point: dict, rule_point: dict, path):
    """curves: {label: curve DataFrame} in display order (first = chosen policy)."""
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    for color, (label, curve) in zip(SERIES, curves.items()):
        # Below 5% approval a handful of accounts drive the rate, so the curve starts there.
        c = curve[curve["approval_rate"] >= 0.05]
        ax.plot(c["approval_rate"] * 100, c["realized_loss_rate"] * 100,
                color=color, linewidth=2, label=label)
    ax.axhline(budget * 100, color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(99, budget * 100 - 1.1, f"Loss budget {budget:.0%}", color=INK_2, fontsize=9, ha="right")

    ax.scatter([chosen_point["approval_rate"] * 100], [chosen_point["realized_loss_rate"] * 100],
               s=70, color=SERIES[0], edgecolor="white", linewidth=2, zorder=5)
    ax.annotate(f"Chosen cutoff: {chosen_point['approval_rate']:.1%} approved,\n"
                f"{chosen_point['realized_loss_rate']:.1%} defaulted balance",
                (chosen_point["approval_rate"] * 100, chosen_point["realized_loss_rate"] * 100),
                xytext=(-150, 40), textcoords="offset points", fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK_2, linewidth=0.8))
    ax.scatter([rule_point["approval_rate"] * 100], [rule_point["realized_loss_rate"] * 100],
               s=70, marker="D", color=INK_2, edgecolor="white", linewidth=2, zorder=5)
    ax.annotate(f"Rule: approve if not late now\n{rule_point['approval_rate']:.1%} approved, "
                f"{rule_point['realized_loss_rate']:.1%} defaulted balance",
                (rule_point["approval_rate"] * 100, rule_point["realized_loss_rate"] * 100),
                xytext=(-40, 45), textcoords="offset points", fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK_2, linewidth=0.8))

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 25)
    ax.set_xlabel("Accounts approved (%), lowest predicted risk first", color=INK_2, fontsize=10)
    ax.set_ylabel("Defaulted balance / approved balance (%)", color=INK_2, fontsize=10)
    ax.set_title("Approval rate vs. loss rate on the held-out test set (6,000 accounts)",
                 color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, 0.93),
              labelcolor=INK_2)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_group_approval(screen: pd.DataFrame, path, screen_level: float):
    """Horizontal bars of approval rate by group for the chosen policy, AIR labelled."""
    rows = screen.iloc[::-1].reset_index(drop=True)
    labels = [f"{r.attribute.replace('_', ' ')}: {r.group}" for r in rows.itertuples()]
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150)
    for i, r in enumerate(rows.itertuples()):
        flagged = r.screen_result.startswith("FLAG")
        color = CRITICAL if flagged else SERIES[0]
        ax.barh(i, r.approval_rate * 100, height=0.62, color=color,
                alpha=1.0 if r.enough_data else 0.35,
                hatch=None if r.enough_data else "////", edgecolor="white", linewidth=0)
        note = f"AIR {r.air:.2f}  (n={r.n:,})"
        if flagged:
            note += "  FLAG: below 0.80"
        elif not r.enough_data:
            note += "  too few to judge"
        ax.text(r.approval_rate * 100 + 1, i, note, va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels, fontsize=9, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Approval rate under the chosen policy (%)", color=INK_2, fontsize=10)
    ax.set_title("Fair-lending screen on the test set: approval rate by group\n"
                 f"AIR = group approval rate / highest rate for that attribute; screen at {screen_level:.2f}",
                 color=INK, fontsize=10.5, loc="left")
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _pct(x):
    return f"{x:.1%}"


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def write_memo(m: dict, candidates_valid: pd.DataFrame, candidates_test: pd.DataFrame,
               screen: pd.DataFrame, calibration: pd.DataFrame, proxy: pd.DataFrame, path):
    chosen, rule, budget = m["chosen"], m["rule"], m["loss_budget"]
    test = chosen["test"]

    cv = candidates_valid.copy()
    cv["approval_rate"] = cv["approval_rate"].map(_pct)
    cv["realized_loss_rate"] = cv["realized_loss_rate"].map(_pct)
    cv["min_air"] = cv["min_air"].map(lambda x: f"{x:.2f}")
    cv["auc"] = cv["auc"].map(lambda x: f"{x:.3f}")

    ct = candidates_test.copy()
    for c in ("approval_rate", "realized_loss_rate", "expected_loss_rate"):
        ct[c] = ct[c].map(_pct)
    ct["min_air"] = ct["min_air"].map(lambda x: f"{x:.2f}")
    ct["auc"] = ct["auc"].map(lambda x: f"{x:.3f}")

    sc = screen[["attribute", "group", "n", "approval_rate", "air", "p_value", "screen_result"]].copy()
    sc["approval_rate"] = sc["approval_rate"].map(_pct)
    sc["air"] = sc["air"].map(lambda x: f"{x:.2f}")
    sc["p_value"] = sc["p_value"].map(lambda x: "ref" if pd.isna(x) else f"{x:.3f}")

    cal = calibration.copy()
    cal["actual_95_interval"] = [f"{lo:.1%} to {hi:.1%}" for lo, hi in zip(cal.actual_low_95, cal.actual_high_95)]
    for c in ("mean_pd", "actual_default_rate"):
        cal[c] = cal[c].map(_pct)
    cal["predicted_minus_actual"] = cal["predicted_minus_actual"].map(lambda x: f"{x * 100:+.1f} pts")
    cal = cal[["attribute", "group", "n", "mean_pd", "actual_default_rate", "actual_95_interval",
               "predicted_minus_actual", "prediction_inside_95"]]

    a = m["all_inputs_test"]
    lda_text = (
        f"On the test set, the model without credit limit approved {_pct(test['approval_rate'])} vs "
        f"{_pct(a['approval_rate'])} for the all-inputs model at the same budget, with minimum AIR "
        f"{test['min_air']:.2f} vs {a['min_air']:.2f} and AUC {test['auc']:.3f} vs {a['auc']:.3f}."
    )
    lo, hi = m["under25_actual_95"]
    inside = "inside" if m["under25_prediction_inside_95"] else "outside"
    u25_text = (
        f"Part of the under-25 gap tracks risk: these accounts defaulted at "
        f"{_pct(m['under25_actual_default_test'])} in the test set (95% interval {lo:.1%} to {hi:.1%}) "
        f"vs {_pct(m['overall_default_test'])} overall. The model's average prediction for them is "
        f"{_pct(m['under25_mean_pd_test'])}, {inside} that interval."
    )
    off = calibration[(calibration["n"] >= m["min_group_n"]) & (~calibration["prediction_inside_95"])]
    if off.empty:
        cal_text = "For every group with enough data, the model's average prediction falls inside the 95% interval of the actual default rate."
    else:
        parts = [f"{r.attribute.replace('_', ' ')} '{r.group}' ({r.predicted_minus_actual * 100:+.1f} pts)"
                 for r in off.itertuples()]
        cal_text = ("The model's average prediction falls outside the 95% interval of the actual default rate for: "
                    + "; ".join(parts) + ". Positive means risk is overstated. A miscalibrated score holds "
                    "groups to different effective standards even under one cutoff.")
        if "marital_status" in set(off["attribute"]):
            cal_text += (" That matters here because Regulation B requires married and unmarried applicants "
                         "to be evaluated by the same standards (12 CFR 1002.6(b)(8)).")
    gap = rule["model_loss_at_rule_approval"] - rule["realized_loss_rate"]
    rule_text = (
        f"Approving the same {rule['approved_n']:,} accounts by lowest predicted risk gives "
        f"{_pct(rule['model_loss_at_rule_approval'])} ({gap * 100:+.1f} pts). "
        + ("So at the rule's volume the model adds little; its value is moving the policy to a point "
           "that meets the budget, which a single rule cannot do."
           if abs(gap) < 0.005 else
           "The model ranks risk better than the rule at the same volume.")
    )

    px = proxy.copy()
    px["auc_all_inputs"] = px["auc_all_inputs"].map(lambda x: f"{x:.2f}")
    px["strongest_single_auc"] = px["strongest_single_auc"].map(lambda x: f"{x:.2f}")

    flags = screen[screen["screen_result"].str.startswith("FLAG")]
    flag_text = ("None." if flags.empty else "; ".join(
        f"{r.attribute.replace('_', ' ')} '{r.group}' (AIR {r.air:.2f}, n={r.n})" for r in flags.itertuples()))

    text = f"""# Account-review approval policy: cutoff and first-pass fair-lending screen

*Independent portfolio project on public data (UCI Default of Credit Card Clients, Taiwan,
April to September 2005, CC BY 4.0). Not a real lender's decision. All numbers below are produced
by `python run.py` and are reproducible.*

## Decision
Which card accounts stay approved for new spending next month, keeping defaulted balance at or
below **{budget:.0%} of approved balance**?

## Recommendation
Use **{chosen['label']}** and approve accounts with predicted default probability at or below
**{chosen['cutoff']:.3f}**. The cutoff was chosen on the validation split and checked once on the
test split (6,000 accounts not used to fit or choose anything).

| Test-set result | Value |
|---|---|
| Accounts approved | {_pct(test['approval_rate'])} ({test['approved_n']:,} of 6,000) |
| Defaulted balance / approved balance (actual) | {_pct(test['realized_loss_rate'])} |
| Same rate predicted by the model | {_pct(test['expected_loss_rate'])} |
| Default rate among approved accounts | {_pct(test['bad_rate'])} |

**Versus the simple rule** (approve if the account is not late on its September statement):
the rule approves {_pct(rule['approval_rate'])} of test accounts with a {_pct(rule['realized_loss_rate'])}
defaulted-balance rate, above the budget. {rule_text}

## Candidates (chosen on validation)
Selection rule, fixed before testing: among candidates within budget on validation, take the highest
approval rate; prefer another candidate if it is within {m['lda_tolerance'] * 100:.0f} point of that
approval rate and has a higher minimum AIR (a less discriminatory alternative).

{_md_table(cv)}

Test-set confirmation (reported for every candidate, not used to choose):

{_md_table(ct)}

## Fair-lending screen (test set, chosen policy)
AIR = a group's approval rate divided by the highest group's rate for that attribute. Groups under
{m['min_group_n']} accounts are shown but not judged. Flags: **{flag_text}**

{_md_table(sc)}

**Calibration by group** (does the model over- or under-state risk for a group?):

{_md_table(cal)}

**Proxy check** (training data): how well the model's inputs predict each protected attribute.
AUC 0.50 means no signal.

{_md_table(px)}

## What this means
- Credit limit is the strongest proxy in the data: on its own it identifies under-25 cardholders
  with AUC {m['proxy_under25_limit_auc']:.2f}. Removing it was tested as a less discriminatory alternative.
  {lda_text}
- {u25_text} Whether the remaining gap is justified is a compliance and legal question, not a
  modeling one.
- {cal_text}
- Hand-off for compliance review: the flagged group, the calibration gaps, the proxy results, and
  every candidate tried (`outputs/candidates_validation.csv`, `outputs/candidates_test.csv`).

## Limitations
- Taiwan 2005 card accounts, not US applicants; US rules (ECOA / Regulation B) are used as a
  framework for the screen, not because they applied to this data.
- These are existing cardholders, so this is an account-review decision, not an origination one.
- Loss = defaulted September balance. No loss-given-default, recoveries, revenue or pricing.
- One random 60/20/20 split; no time-based validation is possible because all accounts share one
  observation window.
- The four-fifths screen comes from US employment guidelines and is used here only as a screen.
- Groups with fewer than {m['min_group_n']} accounts (age 62+, marital status 'other' and
  'unknown') are too small to judge.
"""
    path.write_text(text)
