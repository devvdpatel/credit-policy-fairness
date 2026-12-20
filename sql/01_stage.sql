-- Rename the UCI columns to plain names. One row per card account.
-- UCI naming: PAY_0 is the September 2005 repayment status, PAY_2 August, ... PAY_6 April.
-- BILL_AMT1 / PAY_AMT1 are September statement balance / amount paid in September.
CREATE OR REPLACE TABLE accounts AS
SELECT
    "ID"                         AS account_id,
    "LIMIT_BAL"                  AS credit_limit,
    "SEX"                        AS sex_code,
    "EDUCATION"                  AS education_code,
    "MARRIAGE"                   AS marriage_code,
    "AGE"                        AS age,
    "PAY_0"                      AS pay_status_sep,
    "PAY_2"                      AS pay_status_aug,
    "PAY_3"                      AS pay_status_jul,
    "PAY_4"                      AS pay_status_jun,
    "PAY_5"                      AS pay_status_may,
    "PAY_6"                      AS pay_status_apr,
    "BILL_AMT1"                  AS bill_sep,
    "BILL_AMT2"                  AS bill_aug,
    "BILL_AMT3"                  AS bill_jul,
    "BILL_AMT4"                  AS bill_jun,
    "BILL_AMT5"                  AS bill_may,
    "BILL_AMT6"                  AS bill_apr,
    "PAY_AMT1"                   AS paid_sep,
    "PAY_AMT2"                   AS paid_aug,
    "PAY_AMT3"                   AS paid_jul,
    "PAY_AMT4"                   AS paid_jun,
    "PAY_AMT5"                   AS paid_may,
    "PAY_AMT6"                   AS paid_apr,
    "default payment next month" AS defaulted
FROM raw_input;
