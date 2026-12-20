# Account-review approval policy: cutoff and first-pass fair-lending screen

*Independent portfolio project on public data (UCI Default of Credit Card Clients, Taiwan,
April to September 2005, CC BY 4.0). Not a real lender's decision. All numbers below are produced
by `python run.py` and are reproducible.*

## Decision
Which card accounts stay approved for new spending next month, keeping defaulted balance at or
below **10% of approved balance**?

## Recommendation
Use **Gradient boosting, no credit limit** and approve accounts with predicted default probability at or below
**0.169**. The cutoff was chosen on the validation split and checked once on the
test split (6,000 accounts not used to fit or choose anything).

| Test-set result | Value |
|---|---|
| Accounts approved | 58.9% (3,532 of 6,000) |
| Defaulted balance / approved balance (actual) | 10.1% |
| Same rate predicted by the model | 10.1% |
| Default rate among approved accounts | 10.7% |

**Versus the simple rule** (approve if the account is not late on its September statement):
the rule approves 77.9% of test accounts with a 12.1%
defaulted-balance rate, above the budget. Approving the same 4,676 accounts by lowest predicted risk gives 12.0% (-0.1 pts). So at the rule's volume the model adds little; its value is moving the policy to a point that meets the budget, which a single rule cannot do.

## Candidates (chosen on validation)
Selection rule, fixed before testing: among candidates within budget on validation, take the highest
approval rate; prefer another candidate if it is within 1 point of that
approval rate and has a higher minimum AIR (a less discriminatory alternative).

| name | inputs | cutoff | within_budget | auc | approval_rate | realized_loss_rate | min_air | chosen |
|---|---|---|---|---|---|---|---|---|
| Logistic regression (baseline) | 9 | 0.1413 | True | 0.757 | 55.1% | 10.0% | 0.43 | False |
| Gradient boosting, all inputs | 28 | 0.1647 | True | 0.785 | 56.4% | 10.0% | 0.64 | False |
| Gradient boosting, no credit limit | 26 | 0.1692 | True | 0.784 | 59.0% | 10.0% | 0.74 | True |
| Gradient boosting, no credit limit or utilization | 23 | 0.1447 | True | 0.776 | 54.8% | 9.9% | 0.79 | False |

Test-set confirmation (reported for every candidate, not used to choose):

| name | auc | approval_rate | realized_loss_rate | expected_loss_rate | min_air |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.741 | 55.6% | 11.0% | 10.6% | 0.54 |
| Gradient boosting, all inputs | 0.779 | 55.6% | 10.0% | 9.7% | 0.67 |
| Gradient boosting, no credit limit | 0.779 | 58.9% | 10.1% | 10.1% | 0.75 |
| Gradient boosting, no credit limit or utilization | 0.771 | 54.0% | 11.0% | 10.3% | 0.83 |

## Fair-lending screen (test set, chosen policy)
AIR = a group's approval rate divided by the highest group's rate for that attribute. Groups under
100 accounts are shown but not judged. Flags: **age band 'under 25' (AIR 0.75, n=541)**

| attribute | group | n | approval_rate | air | p_value | screen_result |
|---|---|---|---|---|---|---|
| sex | female | 3598 | 59.9% | 1.00 | ref | pass |
| sex | male | 2402 | 57.3% | 0.96 | 0.045 | pass |
| marital_status | married | 2767 | 59.5% | 1.00 | ref | pass |
| marital_status | single | 3158 | 58.4% | 0.98 | 0.427 | pass |
| marital_status | other | 68 | 55.9% | 0.94 | 0.617 | too few to judge |
| marital_status | unknown | 7 | 57.1% | 0.96 | 1.000 | too few to judge |
| age_band | under 25 | 541 | 45.7% | 0.75 | 0.000 | FLAG: below screen |
| age_band | 25-34 | 2518 | 61.2% | 1.00 | ref | pass |
| age_band | 35-44 | 1855 | 60.6% | 0.99 | 0.684 | pass |
| age_band | 45-61 | 1040 | 56.8% | 0.93 | 0.016 | pass |
| age_band | 62+ | 46 | 60.9% | 0.99 | 1.000 | too few to judge |

**Calibration by group** (does the model over- or under-state risk for a group?):

| attribute | group | n | mean_pd | actual_default_rate | actual_95_interval | predicted_minus_actual | prediction_inside_95 |
|---|---|---|---|---|---|---|---|
| sex | female | 3598 | 21.7% | 21.3% | 20.0% to 22.7% | +0.4 pts | True |
| sex | male | 2402 | 22.6% | 23.4% | 21.7% to 25.1% | -0.7 pts | True |
| marital_status | married | 2767 | 22.1% | 24.1% | 22.6% to 25.8% | -2.1 pts | False |
| marital_status | single | 3158 | 22.1% | 20.5% | 19.1% to 21.9% | +1.6 pts | False |
| marital_status | other | 68 | 21.8% | 17.6% | 10.4% to 28.4% | +4.2 pts | True |
| marital_status | unknown | 7 | 20.1% | 0.0% | 0.0% to 35.4% | +20.1 pts | True |
| age_band | under 25 | 541 | 27.3% | 25.3% | 21.8% to 29.2% | +2.0 pts | True |
| age_band | 25-34 | 2518 | 21.0% | 20.1% | 18.6% to 21.7% | +0.9 pts | True |
| age_band | 35-44 | 1855 | 21.5% | 22.5% | 20.6% to 24.4% | -1.0 pts | True |
| age_band | 45-61 | 1040 | 22.9% | 24.5% | 22.0% to 27.2% | -1.6 pts | True |
| age_band | 62+ | 46 | 21.2% | 23.9% | 13.9% to 37.9% | -2.8 pts | True |

**Proxy check** (training data): how well the model's inputs predict each protected attribute.
AUC 0.50 means no signal.

| protected_target | positives | auc_all_inputs | strongest_single_input | strongest_single_auc |
|---|---|---|---|---|
| female | 10899 | 0.60 | utilization_sep | 0.54 |
| married | 8137 | 0.56 | credit_limit | 0.56 |
| under 25 | 1635 | 0.81 | credit_limit | 0.81 |
| age 45+ | 3156 | 0.58 | utilization_sep | 0.52 |

## What this means
- Credit limit is the strongest proxy in the data: on its own it identifies under-25 cardholders
  with AUC 0.81. Removing it was tested as a less discriminatory alternative.
  On the test set, the model without credit limit approved 58.9% vs 55.6% for the all-inputs model at the same budget, with minimum AIR 0.75 vs 0.67 and AUC 0.779 vs 0.779.
- Part of the under-25 gap tracks risk: these accounts defaulted at 25.3% in the test set (95% interval 21.8% to 29.2%) vs 22.1% overall. The model's average prediction for them is 27.3%, inside that interval. Whether the remaining gap is justified is a compliance and legal question, not a
  modeling one.
- The model's average prediction falls outside the 95% interval of the actual default rate for: marital status 'married' (-2.1 pts); marital status 'single' (+1.6 pts). Positive means risk is overstated. A miscalibrated score holds groups to different effective standards even under one cutoff. That matters here because Regulation B requires married and unmarried applicants to be evaluated by the same standards (12 CFR 1002.6(b)(8)).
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
- Groups with fewer than 100 accounts (age 62+, marital status 'other' and
  'unknown') are too small to judge.
