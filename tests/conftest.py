import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import RAW_COLUMNS  # noqa: E402


@pytest.fixture
def toy_raw() -> pd.DataFrame:
    """Twelve valid accounts in the UCI layout. Row 0 is hand-checked in the tests."""
    rng = np.random.default_rng(0)
    n = 12
    df = pd.DataFrame({
        "ID": np.arange(1, n + 1),
        "LIMIT_BAL": rng.integers(1, 10, n) * 10_000,
        "SEX": rng.integers(1, 3, n),
        "EDUCATION": rng.integers(1, 5, n),
        "MARRIAGE": rng.integers(1, 4, n),
        "AGE": rng.integers(21, 70, n),
    })
    for c in ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]:
        df[c] = rng.integers(-1, 3, n)
    for i in range(1, 7):
        df[f"BILL_AMT{i}"] = rng.integers(0, 50_000, n)
        df[f"PAY_AMT{i}"] = rng.integers(0, 5_000, n)
    df["default payment next month"] = rng.integers(0, 2, n)

    # Hand-checked row: limit 100,000, two months late now, worst 3 months, late in 2 of 6 months.
    df.loc[0, ["LIMIT_BAL", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]] = [100_000, 2, 3, -1, -2, 0, -1]
    df.loc[0, [f"BILL_AMT{i}" for i in range(1, 7)]] = [50_000, 40_000, 30_000, 20_000, 10_000, 20_000]
    df.loc[0, "PAY_AMT1"] = 10_000
    return df[RAW_COLUMNS]
