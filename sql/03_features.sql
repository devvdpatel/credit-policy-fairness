-- Model inputs, exposure, and the protected attributes used ONLY for the fair-lending screen.
-- Repayment status: -1 paid duly, 1..9 months late. -2 and 0 are not in the UCI codebook;
-- they are treated as "not late" for the late-payment features and kept in the raw status columns.
CREATE OR REPLACE TABLE features AS
SELECT
    account_id,
    defaulted,

    -- Fair-lending screen only. Never passed to a model.
    CASE sex_code WHEN 1 THEN 'male' WHEN 2 THEN 'female' END AS sex,
    CASE marriage_code WHEN 1 THEN 'married' WHEN 2 THEN 'single' WHEN 3 THEN 'other'
         ELSE 'unknown' END AS marital_status,
    age,
    CASE WHEN age < 25 THEN 'under 25'
         WHEN age < 35 THEN '25-34'
         WHEN age < 45 THEN '35-44'
         WHEN age < 62 THEN '45-61'
         ELSE '62+' END AS age_band,

    -- Exposure if the account defaults: September balance, credit balances count as zero.
    greatest(bill_sep, 0) AS exposure,

    -- Raw inputs (gradient boosting only)
    credit_limit,
    pay_status_sep, pay_status_aug, pay_status_jul, pay_status_jun, pay_status_may, pay_status_apr,
    bill_sep, bill_aug, bill_jul, bill_jun, bill_may, bill_apr,
    paid_sep, paid_aug, paid_jul, paid_jun, paid_may, paid_apr,

    -- Engineered inputs (all models)
    ln(credit_limit) AS log_credit_limit,
    greatest(pay_status_sep, 0) AS months_late_sep,
    greatest(pay_status_sep, pay_status_aug, pay_status_jul,
             pay_status_jun, pay_status_may, pay_status_apr, 0) AS max_months_late_6m,
    (pay_status_sep > 0)::INT + (pay_status_aug > 0)::INT + (pay_status_jul > 0)::INT
      + (pay_status_jun > 0)::INT + (pay_status_may > 0)::INT + (pay_status_apr > 0)::INT
      AS months_with_delay_6m,
    bill_sep / credit_limit AS utilization_sep,
    (bill_sep + bill_aug + bill_jul + bill_jun + bill_may + bill_apr) / 6.0 / credit_limit
      AS avg_utilization_6m,
    -- Share of the August bill paid in September, capped at 2. No August balance counts as fully paid.
    CASE WHEN bill_aug > 0 THEN least(paid_sep / bill_aug, 2.0) ELSE 1.0 END AS pay_ratio_sep,
    (bill_sep - bill_apr) / credit_limit AS balance_trend_6m,
    (pay_status_sep = -2)::INT AS no_use_sep
FROM accounts
ORDER BY account_id;
