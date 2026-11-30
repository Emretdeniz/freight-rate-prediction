"""Loading and cleaning of the freight load data."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# A label is treated as corrupted when it is more than ~35% away (in log space)
# from a simple robust baseline. In this data there are no rows between 20% and
# 50% away, so the exact cutoff does not matter.
CORRUPT_LOG_THRESHOLD = 0.3


def load(name: str) -> pd.DataFrame:
    """Read a CSV from data/ and parse the date column."""
    return pd.read_csv(DATA_DIR / name, parse_dates=["date"])


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix data-quality issues that exist in both train and validation.

    - Negative weights have normal magnitudes: sign errors, fixed with abs().
    - Missing weights: filled with the median weight of the same equipment type.
    - Missing market_index: filled with that day's average market_index.
    - mi_day: the daily average market_index, used as the market-level feature.
    """
    df = df.copy()
    df["weight"] = df["weight"].abs()
    df["weight"] = df["weight"].fillna(df.groupby("equipment")["weight"].transform("median"))

    df["mi_day"] = df.groupby("date")["market_index"].transform("mean")
    df["market_index"] = df["market_index"].fillna(df["mi_day"])
    return df


def flag_corrupted_labels(df: pd.DataFrame) -> pd.Series:
    """Return True for rows whose posted_rate is implausible.

    We fit a robust (Huber) regression of log(rate per mile) on equipment,
    distance, market level and month, and flag rows that sit far away from it.
    A flat $/mile cutoff would miss these: short hauls are legitimately expensive
    per mile, and some corrupted prices still look normal per mile.
    """
    X = pd.get_dummies(df["equipment"]).astype(float)
    X["log_distance"] = np.log(df["distance"])
    X["inv_distance"] = 1 / df["distance"]
    X["log_mi_day"] = np.log(df["mi_day"])
    X["month"] = df["date"].dt.month
    y = np.log(df["posted_rate"] / df["distance"])

    baseline = HuberRegressor(max_iter=500).fit(X, y)
    residual = y - baseline.predict(X)
    return residual.abs() > CORRUPT_LOG_THRESHOLD


def load_train() -> pd.DataFrame:
    """Cleaned labelled data with an is_corrupted column (rows are kept, not dropped)."""
    df = clean(load("train_test.csv"))
    df["is_corrupted"] = flag_corrupted_labels(df)
    return df


def load_validation() -> pd.DataFrame:
    return clean(load("validation.csv"))
