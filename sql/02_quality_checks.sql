-- One row per rule. severity = 'error' stops the pipeline; 'warning' is reported and handled.
WITH pay AS (
    SELECT account_id, unnest([pay_status_sep, pay_status_aug, pay_status_jul,
                               pay_status_jun, pay_status_may, pay_status_apr]) AS status
    FROM accounts
),
row_dupes AS (
    SELECT count(*) - count(DISTINCT (credit_limit, sex_code, education_code, marriage_code, age,
        pay_status_sep, pay_status_aug, pay_status_jul, pay_status_jun, pay_status_may, pay_status_apr,
        bill_sep, bill_aug, bill_jul, bill_jun, bill_may, bill_apr,
        paid_sep, paid_aug, paid_jul, paid_jun, paid_may, paid_apr, defaulted)) AS n
    FROM accounts
)
SELECT 'duplicate account_id' AS rule, 'error' AS severity,
       count(*) - count(DISTINCT account_id) AS failing_rows FROM accounts
UNION ALL
SELECT 'missing value in any column', 'error',
       count(*) FILTER (WHERE account_id IS NULL OR credit_limit IS NULL OR sex_code IS NULL
           OR education_code IS NULL OR marriage_code IS NULL OR age IS NULL OR defaulted IS NULL
           OR pay_status_sep IS NULL OR pay_status_aug IS NULL OR pay_status_jul IS NULL
           OR pay_status_jun IS NULL OR pay_status_may IS NULL OR pay_status_apr IS NULL
           OR bill_sep IS NULL OR bill_aug IS NULL OR bill_jul IS NULL OR bill_jun IS NULL
           OR bill_may IS NULL OR bill_apr IS NULL OR paid_sep IS NULL OR paid_aug IS NULL
           OR paid_jul IS NULL OR paid_jun IS NULL OR paid_may IS NULL OR paid_apr IS NULL)
FROM accounts
UNION ALL
SELECT 'default flag not 0 or 1', 'error', count(*) FILTER (WHERE defaulted NOT IN (0, 1)) FROM accounts
UNION ALL
SELECT 'sex code not 1 or 2', 'error', count(*) FILTER (WHERE sex_code NOT IN (1, 2)) FROM accounts
UNION ALL
SELECT 'age outside 18-100', 'error', count(*) FILTER (WHERE age < 18 OR age > 100) FROM accounts
UNION ALL
SELECT 'credit limit not positive', 'error', count(*) FILTER (WHERE credit_limit <= 0) FROM accounts
UNION ALL
SELECT 'repayment status outside -2..9', 'error',
       count(DISTINCT account_id) FILTER (WHERE status < -2 OR status > 9) FROM pay
UNION ALL
SELECT 'education code not documented (0, 5, 6)', 'warning',
       count(*) FILTER (WHERE education_code NOT IN (1, 2, 3, 4)) FROM accounts
UNION ALL
SELECT 'marital code not documented (0)', 'warning',
       count(*) FILTER (WHERE marriage_code NOT IN (1, 2, 3)) FROM accounts
UNION ALL
SELECT 'repayment status -2 or 0 (not in UCI codebook)', 'warning',
       count(DISTINCT account_id) FILTER (WHERE status IN (-2, 0)) FROM pay
UNION ALL
SELECT 'negative September bill (credit balance)', 'warning',
       count(*) FILTER (WHERE bill_sep < 0) FROM accounts
UNION ALL
SELECT 'rows identical apart from account_id', 'warning', n FROM row_dupes;
