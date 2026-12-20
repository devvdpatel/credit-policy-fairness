# Credit approval cutoff with a fair-lending screen

A credit policy analyst has to answer two questions before a new approval cutoff goes live:
**does it keep losses inside the risk appetite, and does it pass a first-pass fair-lending review?**
This project answers both, end to end, on 30,000 public credit card accounts.

Independent portfolio project. Public data, no real lender, no real customers affected.

![Approval rate vs loss rate](outputs/approval_loss_curve.png)

## Results (held-out test set, 6,000 accounts)

The cutoff was set on the validation split and the test split was used once.

| | Chosen policy | Same model with credit limit | Rule: approve if not late now |
|---|---|---|---|
| Accounts approved | **58.9%** | 55.6% | 77.9% |
| Defaulted balance / approved balance | **10.1%** (budget 10%) | 10.0% | 12.1% (over budget) |
| Model's predicted loss rate | 10.1% | 9.7% | n/a |
| AUC | 0.779 | 0.779 | n/a |
| Lowest adverse impact ratio (AIR) | **0.75** (age under 25) | 0.67 | n/a |

What the analysis found:
- **Credit limit is a proxy for age.** On its own it separates under-25 cardholders from everyone
  else with AUC 0.81 (training data). Removing it from the model, as a less discriminatory
  alternative, kept AUC the same, approved 3.2 points more accounts at the same budget, and raised
  the lowest AIR from 0.67 to 0.75.
- **Under-25 approvals are still flagged** (AIR 0.75, below the 0.80 screen). Part of the gap tracks
  risk: under-25 accounts defaulted at 25.3% vs 22.1% overall, and the model's average prediction
  for them (27.3%) sits inside the 95% interval of that rate. Whether the rest is justified is a
  compliance question; the memo hands it over with the evidence.
- **Calibration differs by marital status**: the model overstates risk for single cardholders by
  1.6 points and understates it for married ones by 2.1 points, both outside the 95% interval.
- **The rule is not beaten at its own volume.** Approving the same 4,676 accounts by model score
  gives 12.0% vs the rule's 12.1%. The model's value here is reaching a point that meets the
  budget, which a single rule cannot do.

Full write-up: [`outputs/policy_memo.md`](outputs/policy_memo.md). Group results:
[`outputs/approval_by_group.png`](outputs/approval_by_group.png).

## Data

- **Source:** Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning
  Repository. https://doi.org/10.24432/C55S3H. License: CC BY 4.0.
- **Content:** 30,000 card accounts at a Taiwanese bank, April to September 2005: credit limit,
  six months of repayment status, bills and payments, sex, education, marital status, age, and
  whether the account defaulted on the October 2005 payment (6,636 did, 22.1%).
- **Why this dataset:** it is the only well-documented public file I found with both a repayment
  outcome (needed for a loss curve) and protected attributes (needed for a fair-lending screen).
  HMDA has protected attributes but no repayment outcome; Lending Club has outcomes but no
  protected attributes.
- **File check:** `scripts/download_data.py` downloads the zip from UCI and compares the .xls with
  the SHA-256 of the file this project was built on
  (`30c6be3a...0933`, metadata: Excel file created 2006, last saved 2016-01-26). If the hash differs,
  it falls back to checking 30,000 rows and 6,636 defaults.

## Approach

1. **Load and check (DuckDB SQL, `sql/`).** Hard rules stop the run (duplicate IDs, missing values,
   invalid codes, age or limit out of range). Soft issues are reported and handled: 345 undocumented
   education codes, 54 undocumented marital codes, repayment codes -2 and 0 that the codebook does
   not define (treated as "not late"), 590 negative balances (exposure set to 0), 35 rows identical
   apart from ID (kept, different accounts). See `outputs/data_quality.csv`.
2. **Features (SQL).** Months late, worst delinquency in 6 months, months with a delay,
   utilization, share of last bill paid, balance trend. Sex, marital status, age, education and the
   account ID never reach a model.
3. **Split.** Stratified 60/20/20 train / validation / test, fixed seed.
4. **Risk appetite.** Defaulted balance at most 10% of approved balance. Set from the training split
   (approving everyone there gives 20.7%) before any model was fit. Loss = September balance of
   accounts that default; no recovery or loss-given-default assumption.
5. **Candidates.** A logistic regression baseline, gradient boosting with all inputs, and two
   less-discriminatory alternatives built from the proxy check: without credit limit, and without
   credit limit or the ratios built on it.
6. **Cutoff and choice (validation only).** Each candidate's cutoff is the highest approval rate that
   keeps validation losses within budget. Selection rule, fixed in `src/config.py` before testing:
   take the highest approval rate, but prefer a candidate within 1 point of it that has a higher
   minimum AIR.
7. **Fair-lending screen (test).** Approval rate and AIR by sex, marital status and age band, with
   Fisher exact p-values; calibration by group with 95% intervals; proxy check of model inputs.
8. **Report.** Memo, curve, group chart and CSVs in `outputs/`, all generated by `run.py`.

### About the fair-lending screen
- The protected attributes screened match prohibited bases in Regulation B (ECOA): sex, marital
  status and age ([12 CFR 1002.2(z)](https://www.consumerfinance.gov/rules-policy/regulations/1002/2/)).
  Age 62+ is shown separately because Regulation B defines "elderly" as 62 or older and limits how
  an elderly applicant's age may be used ([1002.6(b)(2)](https://www.consumerfinance.gov/rules-policy/regulations/1002/6/)).
- The 0.80 AIR threshold comes from the four-fifths rule in US employment guidelines
  ([29 CFR 1607.4(D)](https://www.ecfr.gov/current/title-29/subtitle-B/chapter-XIV/part-1607/section-1607.4)).
  It is used here only as a screen. It is not a lending standard or a legal finding.
- Reviewing inputs that may act as proxies and searching for less discriminatory models are steps
  the CFPB described in its January 2025
  [Supervisory Highlights on advanced technologies](https://files.consumerfinance.gov/f/documents/cfpb_supervisory-highlights-advanced-technologies_2025-01.pdf).
- US rules did not apply to this Taiwanese data. They are used as the framework a US lender would use.

## Limitations

- Existing cardholders, not applicants, so this is an account-review decision, not origination.
- 2005 Taiwan data; levels such as the 22% default rate do not transfer to a US portfolio.
- No revenue, pricing, recoveries or loss-given-default, so the curve is about losses, not profit.
- One random split. All accounts share one observation window, so time-based validation is not
  possible. The 3.2-point approval gain from dropping credit limit comes from one split; a bootstrap
  or repeated splits would show how stable it is.
- Groups under 100 accounts (age 62+, marital status "other" and "unknown") are reported but not judged.

## Run it

Requires Python 3.12 or newer (tested on 3.13).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py      # about 5 MB from UCI, verified by hash
python run.py                        # about 10 seconds, writes outputs/
python -m pytest                     # 36 checks, about 15 seconds
```

## What is tested

`tests/` holds 36 pytest checks:
- **Data rules:** every hard rule raises a clear error on bad input (duplicate ID, missing value,
  invalid sex code, age, limit, repayment code, default flag, missing column, missing file); soft
  issues are counted; engineered features match a hand calculation.
- **Leakage:** no candidate uses the ID, the target, exposure or a protected attribute; the split is
  disjoint, complete and stratified.
- **Policy math:** loss curves match hand calculations, ties are approved together, zero exposure is
  safe, cutoff selection respects the budget, the selection rule behaves as documented.
- **Fair-lending math:** AIR and flags on a hand-built example, small groups never used as the
  reference, Wilson interval, calibration by group, and a proxy check that finds a planted proxy and
  ignores noise.
- **End to end (real data):** 30,000 rows and 6,636 defaults reconcile through the split; the chosen
  policy meets the budget on validation and stays within 1 point of it on test; predicted and actual
  loss rates agree within 1 point; every output is written; the download script extracts and
  verifies a zip.

## Layout

```
run.py                 whole workflow
sql/                   staging, data checks, features (DuckDB)
src/data.py            load, check, split
src/model.py           rule baseline, logistic regression, gradient boosting, candidates
src/policy.py          approval-loss curve, cutoff, selection rule
src/fairness.py        AIR screen, calibration by group, proxy check
src/report.py          figures and memo
scripts/download_data.py
tests/
outputs/               generated results (committed so they can be read on GitHub)
docs/plan.md           project plan, acceptance criteria, schedule
```
