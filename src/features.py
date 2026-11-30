"""Feature engineering shared by training and prediction."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Time is measured from the first training day, in months.
TIME_ORIGIN = pd.Timestamp("2025-01-01")
DAYS_PER_MONTH = 30.44

EQUIPMENT_CODES = {"Dry Van": 0, "Flatbed": 1, "Reefer": 2}

# Stage 1 (linear): effects that are roughly straight lines and must extend past
# the training range (later dates, cities further south).
LINEAR_FEATURES = [
    "is_flatbed", "is_reefer",          # equipment premium vs Dry Van
    "log_distance", "inv_distance",     # fixed cost + per-mile cost
    "weight_10k",                       # heavier loads pay slightly more
    "log_market_index", "log_mi_day",   # load-level and day-level market heat
    "months",                           # upward price trend over time
    "mean_lat", "mean_lon",             # city premium follows geography
    "dow_1", "dow_2", "dow_3", "dow_4", "dow_5", "dow_6",  # weekday vs Monday
]

# Stage 2 (gradient boosting): no time feature on purpose, so the trees cannot
# memorise a date level that will not carry over to Nov-Dec.
TREE_FEATURES = [
    "distance", "equipment_code", "weight", "market_index", "day_of_week",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add model features to a cleaned frame (see data.clean)."""
    out = df.copy()
    out["equipment_code"] = out["equipment"].map(EQUIPMENT_CODES)
    out["is_flatbed"] = (out["equipment"] == "Flatbed").astype(float)
    out["is_reefer"] = (out["equipment"] == "Reefer").astype(float)

    out["log_distance"] = np.log(out["distance"])
    out["inv_distance"] = 1.0 / out["distance"]
    out["weight_10k"] = out["weight"] / 10_000

    out["log_market_index"] = np.log(out["market_index"])
    out["log_mi_day"] = np.log(out["mi_day"])

    out["months"] = (out["date"] - TIME_ORIGIN).dt.days / DAYS_PER_MONTH
    out["day_of_week"] = out["date"].dt.day_of_week
    for day in range(1, 7):
        out[f"dow_{day}"] = (out["day_of_week"] == day).astype(float)

    out["mean_lat"] = (out["pickup_lat"] + out["delivery_lat"]) / 2
    out["mean_lon"] = (out["pickup_lon"] + out["delivery_lon"]) / 2
    return out


def target(df: pd.DataFrame) -> pd.Series:
    """Model target: log of rate per mile."""
    return np.log(df["posted_rate"] / df["distance"])
