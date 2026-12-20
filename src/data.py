"""Load the UCI file, run the SQL checks, build features, and split the data."""

from pathlib import Path

import duckdb
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config

RAW_COLUMNS = [
    "ID", "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
    "default payment next month",
]

# Columns that must never reach a model: identifiers, the target, protected attributes,
# education (excluded as a precaution because it can stand in for protected traits) and exposure.
NON_MODEL_COLUMNS = {
    "account_id", "defaulted", "sex", "marital_status", "age", "age_band", "exposure",
}


class DataQualityError(ValueError):
    """Raised when a hard data rule fails."""


def read_raw(path: Path = config.RAW_XLS) -> pd.DataFrame:
    """Read the UCI .xls. Row 1 holds X1..X23 labels, row 2 the real column names."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found: {path}\nRun: python scripts/download_data.py"
        )
    df = pd.read_excel(path, header=1)
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise DataQualityError(f"Unexpected file layout, missing columns: {missing}")
    return df[RAW_COLUMNS]


def _run_sql(con: duckdb.DuckDBPyConnection, name: str) -> duckdb.DuckDBPyConnection:
    return con.execute((config.SQL_DIR / name).read_text())


def build_features(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stage the raw frame in DuckDB, check it, and return (features, quality_report).

    Raises DataQualityError if any error-severity rule fails.
    """
    missing = [c for c in RAW_COLUMNS if c not in raw.columns]
    if missing:
        raise DataQualityError(f"Input is missing columns: {missing}")
    con = duckdb.connect()
    con.register("raw_input", raw)
    _run_sql(con, "01_stage.sql")
    quality = _run_sql(con, "02_quality_checks.sql").df()
    quality["failing_rows"] = quality["failing_rows"].astype(int)

    errors = quality[(quality.severity == "error") & (quality.failing_rows > 0)]
    if not errors.empty:
        detail = "; ".join(f"{r.rule}: {r.failing_rows} rows" for r in errors.itertuples())
        raise DataQualityError(f"Hard data rules failed: {detail}")

    _run_sql(con, "03_features.sql")
    features = con.execute("SELECT * FROM features").df()
    con.close()
    return features, quality


def model_columns(features: pd.DataFrame) -> list[str]:
    return [c for c in features.columns if c not in NON_MODEL_COLUMNS]


def split(features: pd.DataFrame, seed: int = config.SEED):
    """Stratified 60/20/20 split on the default flag. Returns train, valid, test."""
    train_valid, test = train_test_split(
        features, test_size=config.TEST_SHARE, stratify=features["defaulted"], random_state=seed
    )
    valid_share = config.VALID_SHARE / (1 - config.TEST_SHARE)
    train, valid = train_test_split(
        train_valid, test_size=valid_share, stratify=train_valid["defaulted"], random_state=seed
    )
    return train.reset_index(drop=True), valid.reset_index(drop=True), test.reset_index(drop=True)
