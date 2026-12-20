# Project plan

## Target role
Early-career risk and analytics analyst at a consumer lender. The work that matters most in those
postings, in order:
1. SQL and Python to build reporting and analysis (required).
2. Using data to set or tune risk strategy: approvals, conversion, losses (core of the job).
3. Foundational statistical modeling and data mining (required).
4. Monitoring performance and flagging risks to senior analysts (core).
5. Understanding consumer lending rules and fair-lending principles (nice to have, valued).

## Concepts compared
| Concept | Relevance | Fits 8-10 hours | Evidence a reviewer can inspect | Differentiator | Problem |
|---|---|---|---|---|---|
| HMDA mortgage denials + fair-lending regression | Fair lending: strong. Losses: none | Yes, with a county filter | Real US regulatory data | Controlled denial-gap analysis | No repayment outcome, so no loss curve; mortgage, not unsecured credit |
| Lending Club default model + approval/loss curve | Losses: strong, unsecured installment loans | Tight (large file, cleaning) | Charge-offs and recoveries | Profit curve | No protected attributes, so no fair-lending check; source and terms are unclear |
| **UCI card default: cutoff + fair-lending screen** | Losses and fair lending in one dataset | Yes (30,000 rows) | Hand-checkable curve math, AIR tables, tests | Proxy check that drives a less-discriminatory-alternative search inside the cutoff decision | Taiwan 2005 existing cardholders, not US applicants |

Chosen: the third. It is the only option that supports all three parts (default model, approval vs
loss curve, fair-lending check) with a clear license.

## One workflow
- **Stakeholder:** a credit policy lead for a card portfolio.
- **Problem:** set next month's account-review cutoff so defaulted balance stays within 10% of
  approved balance, and hand compliance a first-pass fair-lending screen.
- **Input:** UCI file. **Processing:** SQL checks and features, models, curve, cutoff, screen.
  **Output:** a one-page memo with a recommended cutoff, curve, group table and flags.
  **Decision supported:** approve the cutoff or send it back with named concerns.

## Requirement to evidence
| Requirement | Where to look |
|---|---|
| SQL | `sql/02_quality_checks.sql` (12 rules), `sql/03_features.sql` |
| Python, reproducible reporting | `run.py`, `src/`, `outputs/` regenerated in about 10 seconds |
| Statistical modeling | logistic baseline vs gradient boosting, AUC, calibration by decile and group |
| Approval vs loss strategy | `outputs/approval_loss_curve.png`, cutoff rule in `src/policy.py` |
| Monitoring and flagging | data quality report, AIR flags, calibration gaps |
| Fair-lending principles | `src/fairness.py`, memo section, sources in README |
| Verifying outputs | 36 tests including hand-calculated curves and an end-to-end reconciliation |

## Acceptance criteria (all met, see `tests/test_pipeline.py`)
1. 30,000 rows and 6,636 defaults reconcile through checks, features and split.
2. Hard data rules raise clear errors on bad input; soft issues are counted.
3. No model input is an ID, the target, exposure or a protected attribute.
4. The cutoff is set on validation, and test loss is within 1 point of the 10% budget (actual: 10.1%).
5. Model-predicted and actual test loss rates agree within 1 point (actual: 10.1% vs 10.1%).
6. Comparison against a simple rule and a logistic baseline.
7. Fair-lending screen covers sex, marital status and age, with small groups marked, not judged.
8. One command produces the memo, figures and tables.

**Excluded:** revenue and profit, pricing, recoveries, adverse-action reasons, dashboards.
**First cuts if time ran short:** proxy check, then the fourth candidate, then the group chart.
Tests and README were not to be cut.

## Two-day schedule (8 hours + 2 hours contingency)
| Day | Block | Hours |
|---|---|---|
| 1 | Setup, find and verify data (30-minute cap), read codebook | 1.0 |
| 1 | SQL staging, data checks, features | 1.25 |
| 1 | Split, rule baseline, logistic and gradient boosting | 1.0 |
| 1 | Approval-loss curve and cutoff selection | 0.75 |
| 2 | Fair-lending screen: AIR, calibration by group | 1.0 |
| 2 | Proxy check and less-discriminatory-alternative candidates | 0.75 |
| 2 | Tests and fixes | 1.0 |
| 2 | Memo, figures, README | 1.25 |
| | **Planned total** | **8.0** |
| | Contingency (data quirks, debugging) | up to 2.0 |
